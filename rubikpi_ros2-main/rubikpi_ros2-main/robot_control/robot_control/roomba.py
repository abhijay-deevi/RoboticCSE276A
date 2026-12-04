import math
import os
import time

import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.time import Time
from std_msgs.msg import Float32MultiArray
from apriltag_msgs.msg import AprilTagDetectionArray
from tf2_ros import Buffer, TransformListener
from ament_index_python.packages import get_package_share_directory

from robot_control.ekf_slam import EkfSlam
from robot_control.coverage import Roomba, load_map, wheels, wrap
from robot_control.slam_drive import (START_DELAY, DT, CAMERA_OFFSET, SPEED_NOISE, TURN_NOISE,
                                      MEAS_NOISE, MEAS_NOISE_PER_M, OUTLIER_GATE)

START_POSITION_STD = 0.03 # this just gives some wiggle room        
START_ANGLE_STD = math.radians(3)  
RELOCALIZE_AFTER = 15        
RELOCALIZE_POSITION_STD = 0.05
RELOCALIZE_ANGLE_STD = math.radians(5)


class RoombaNode(Node):
    def __init__(self): # loading up the map and setting up all the parts
        super().__init__('roomba')
        m = load_map(os.path.join(get_package_share_directory('robot_control'),
                                  'config', 'hw5_map.yaml'))
        self.brain = Roomba(m)
        self.tags = m['tags']

        # we used ekf to help figure out its own position and make the map of tag positions
        self.ekf = EkfSlam(SPEED_NOISE, TURN_NOISE, MEAS_NOISE, MEAS_NOISE_PER_M, OUTLIER_GATE)
        s = m['start']
        self.ekf.ids = list(m['tags'])
        self.ekf.x = np.array([s['x'], s['y'], s['theta']] +
                              [v for t in m['tags'].values() for v in (t['x'], t['y'])])
        self.ekf.P = np.diag([START_POSITION_STD ** 2] * 2 + [START_ANGLE_STD ** 2] +
                             [1e-8] * (2 * len(m['tags'])))

        self.v, self.w = 0.0, 0.0 # this next stuff is keepign track of stuff
        self.camera_up_time = None
        self.started = False
        self.last_fix = time.time()
        self.rejected_in_row = 0
        self.last_status = 0.0
        self.seen = {}

        # saves trajectory and measurements
        self.run_dir = os.path.expanduser(f"~/hw5_runs/run_{time.strftime('%Y%m%d_%H%M%S')}")
        os.makedirs(self.run_dir)
        # line-buffered so nothing is lost if the run is cut short
        self.traj_file = open(os.path.join(self.run_dir, 'trajectory.csv'), 'w', buffering=1)
        self.traj_file.write('time,x,y,theta,v,w,behavior,coverage\n')
        self.meas_file = open(os.path.join(self.run_dir, 'measurements.csv'), 'w', buffering=1)
        self.meas_file.write('time,tag_id,forward,left,result\n')

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.create_subscription(AprilTagDetectionArray, '/detections', self.on_detections, 10)
        self.motor_pub = self.create_publisher(Float32MultiArray, 'motor_commands', 10)

        self.start_time = time.time()
        self.create_timer(DT, self.loop)
        self.get_logger().info(f'Roomba: {len(self.brain.route) // 2} lanes. '
                               f'Logging to {self.run_dir}. Waiting for camera...')

    def on_detections(self, msg): # this gues new cam pics w tags
        if self.camera_up_time is None:
            self.camera_up_time = time.time()
        if self.v == 0.0 and self.w != 0.0: 
            return  # skips bad images
        if Time.from_msg(msg.header.stamp).nanoseconds < self.brain.turn_ended * 1e9:
            return 
        readings = []
        for det in msg.detections:
            if det.id not in self.ekf.ids:
                continue
            try:
                t = self.tf_buffer.lookup_transform('camera_frame', f'tag36h11:{det.id}', Time())
            except Exception:
                continue
            readings.append((det.id, t.transform.translation.z + CAMERA_OFFSET,
                             -t.transform.translation.x))

        #checks if it needs to re localize
        if self.rejected_in_row >= RELOCALIZE_AFTER and len(readings) >= 2:
            self.relocalize(readings)
        for tag_id, forward, left in readings: # this updates the ekf stuff
            result = self.ekf.update(tag_id, forward, left)
            if result == 'updated':
                self.last_fix = time.time()
                self.seen[tag_id] = self.seen.get(tag_id, 0) + 1
                self.rejected_in_row = 0
            else:
                self.rejected_in_row += 1
            self.meas_file.write(f'{time.time() - self.start_time:.2f},{tag_id},'
                                 f'{forward:.4f},{left:.4f},{result}\n')

    def relocalize(self, readings):
        # gets the pose based off the 2 tags and it gets the 2 farthest ones 
        # then it compares the directions of the 2 tags and that picks the heading for the robo, then gets tag position and THEN it relocalizes
        (ia, fa, la), (ib, fb, lb) = max(
            ((a, b) for i, a in enumerate(readings) for b in readings[i + 1:]), 
            key=lambda ab: math.hypot(ab[0][1] - ab[1][1], ab[0][2] - ab[1][2]))
        ta, tb = self.tags[ia], self.tags[ib]
        theta = wrap(math.atan2(tb['y'] - ta['y'], tb['x'] - ta['x']) - math.atan2(lb - la, fb - fa))
        c, s = math.cos(theta), math.sin(theta)
        self.ekf.x[0:3] = [ta['x'] - (c * fa - s * la), ta['y'] - (s * fa + c * la), theta]
        self.ekf.P[0:3, :] = 0.0
        self.ekf.P[:, 0:3] = 0.0
        self.ekf.P[0:3, 0:3] = np.diag([RELOCALIZE_POSITION_STD ** 2] * 2 + [RELOCALIZE_ANGLE_STD ** 2])
        self.rejected_in_row = 0
        self.get_logger().warn(f'Re-localized from tags {ia} and {ib}: ({self.ekf.x[0]:.2f}, '
                               f'{self.ekf.x[1]:.2f}) facing {math.degrees(theta):.0f} deg')

    def loop(self): # This is like the main process that does the prediction and updates
        if not self.started:
            self.drive(0.0, 0.0)
            if self.camera_up_time is None or time.time() - self.camera_up_time < START_DELAY:
                return
            self.started = True
            self.start_time = self.last_fix = time.time()
            self.get_logger().info('GO!')
        if self.brain.done:
            self.drive(0.0, 0.0)
            return

        self.ekf.predict(self.v, self.w, DT) # this is movement based on the ekf stuf and it does the main step
        x, y, theta = self.ekf.x[0], self.ekf.x[1], self.ekf.x[2]
        now = time.time()
        self.drive(*self.brain.step(x, y, theta, now, self.last_fix))
        self.traj_file.write(f'{now - self.start_time:.2f},{x:.4f},{y:.4f},{theta:.4f},'
                             f'{self.v:.4f},{self.w:.4f},{self.brain.behavior},'
                             f'{self.brain.coverage():.4f}\n')

        if now - self.last_status >= 2.0: #logging stuff
            self.get_logger().info(
                f'[{now - self.start_time:5.1f} s] lane {self.brain.index // 2 + 1}/'
                f'{len(self.brain.route) // 2}, at ({x:.2f}, {y:.2f}) facing '
                f'{math.degrees(theta):.0f} deg, {self.brain.behavior}, '
                f'covered {100 * self.brain.coverage():.0f}%, tags seen {self.seen or "none"}')
            self.seen, self.last_status = {}, now
            for f in (self.traj_file, self.meas_file):
                f.flush()
                os.fsync(f.fileno())
        if self.brain.done:
            self.get_logger().info(f'Finished ({self.brain.reason}): covered '
                                   f'{100 * self.brain.coverage():.0f}%. Results in {self.run_dir}')

    def drive(self, v, w): 
        self.v, self.w = v, w
        msg = Float32MultiArray()
        msg.data = [float(c) for c in wheels(v, w)]  # [left, right]
        self.motor_pub.publish(msg)


def main(args=None):
    rclpy.init(args=args)
    node = RoombaNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    node.traj_file.close()
    node.meas_file.close()
    try:
        node.drive(0.0, 0.0)
    except Exception:
        pass  # already shut down; motor_control stops the wheels 0.15 s after commands stop
    node.destroy_node()
    if rclpy.ok():
        rclpy.shutdown()


if __name__ == '__main__':
    main()
