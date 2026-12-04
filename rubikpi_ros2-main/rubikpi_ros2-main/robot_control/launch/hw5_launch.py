"""HW5: camera, AprilTag detector, motor driver and the Roomba in one command.

  ros2 launch robot_control hw5_launch.py
"""

from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare

TAG_SIZE = 0.1524  # black square of our HW5 tags (m). TODO: confirm 6 in is the black square


def generate_launch_description():
    camera = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(PathJoinSubstitution([
            FindPackageShare('robot_vision_camera'), 'launch', 'robot_vision_camera.launch.py'])),
        launch_arguments={'image_rectify': 'true'}.items())

    # Light tag detection (half-size image, 2 cores), as in HW4: the full load plus the motors
    # kept restarting the robot's computer
    apriltag = Node(
        package='apriltag_ros',
        executable='apriltag_node',
        parameters=[{'family': '36h11', 'size': TAG_SIZE, 'image_transport': 'compressed',
                     'detector.decimate': 2.0, 'detector.threads': 2}],
        remappings=[('image_rect', '/camera/image_raw'),
                    ('camera_info', '/camera/camera_info')])

    motor = Node(package='robot_control', executable='motor_control', output='screen')
    roomba = Node(package='robot_control', executable='roomba', output='screen')

    return LaunchDescription([camera, apriltag, motor, roomba])
