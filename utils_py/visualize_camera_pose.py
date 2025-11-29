import open3d as o3d
import numpy as np
import cv2
import json
import os
import tqdm

class TrajectoryVisualizer:
    """一个用于可视化相机位姿轨迹的类"""
    def __init__(self, data_root_dir, num_frames=100):
        self.data_root_dir = data_root_dir
        self.num_frames = num_frames
        self.pose_filenames = [os.path.join(self.data_root_dir, "traj", f"{i}.npy") for i in range(self.num_frames)]
        self.camera_poses = []

    def load_poses(self):
        """加载所有相机位姿"""
        print("Loading camera poses...")
        for pose_filename in tqdm.tqdm(self.pose_filenames):
            if os.path.exists(pose_filename):
                self.camera_poses.append(np.load(pose_filename))
        if not self.camera_poses:
            print("Warning: No pose files found.")
        else:
            print(f"Loaded {len(self.camera_poses)} poses.")

    def get_trajectory_geometries(self):
        """创建用于可视化轨迹的几何体（坐标系和连接线）"""
        geometries = []
        
        if not self.camera_poses:
            return geometries

        # 创建相机位姿的坐标系，并标记起点和终点
        # 起点 (绿色，较大)
        start_pose = self.camera_poses[0]
        mesh_frame_start = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.2)
        mesh_frame_start.transform(start_pose)
        geometries.append(mesh_frame_start)

        # 中间点 (较小)
        for pose in self.camera_poses[1:-1]:
            mesh_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.05)
            mesh_frame.transform(pose)
            geometries.append(mesh_frame)

        # 终点 (蓝色，较大)
        if len(self.camera_poses) > 1:
            end_pose = self.camera_poses[-1]
            mesh_frame_end = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.2)
            # 改变终点坐标系颜色以区分
            mesh_frame_end.paint_uniform_color([0, 0, 1]) # 蓝色
            mesh_frame_end.transform(end_pose)
            geometries.append(mesh_frame_end)

        # 创建连接相机中心的轨迹线
        if len(self.camera_poses) > 1:
            points = [pose[:3, 3] for pose in self.camera_poses]
            lines = [[i, i + 1] for i in range(len(points) - 1)]
            colors = [[1, 0, 0] for _ in range(len(lines))]  # 红色轨迹线

            line_set = o3d.geometry.LineSet(
                points=o3d.utility.Vector3dVector(points),
                lines=o3d.utility.Vector2iVector(lines),
            )
            line_set.colors = o3d.utility.Vector3dVector(colors)
            geometries.append(line_set)
            
        return geometries

def load_camera_info(camera_info_filename):
    """加载相机信息（例如内参）"""
    with open(camera_info_filename, 'r') as f:
        camera_info = json.load(f)
    return camera_info

def load_rgb_image(rgb_image_filename):
    """加载RGB图像"""
    return cv2.imread(rgb_image_filename)

def load_point_cloud(depth_image_filename, camera_info, rgb_image=None, num_points=1000):
    """加载深度图像并采样指定数量的点，将其转换为点云"""
    # 读取深度图像（单位为米）
    depth_image = np.load(depth_image_filename)

    # 从相机信息中提取内参
    fx = camera_info['k'][0]
    fy = camera_info['k'][4]
    cx = camera_info['k'][2]
    cy = camera_info['k'][5]

    # 找到所有有效的深度点
    v_coords, u_coords = np.where(depth_image > 0)
    
    # 如果有效点数量超过了采样数，则进行随机采样
    if len(v_coords) > num_points:
        indices = np.random.choice(len(v_coords), num_points, replace=False)
        v_coords = v_coords[indices]
        u_coords = u_coords[indices]

    # 获取采样点的深度值
    depths = depth_image[v_coords, u_coords]

    # 计算三维坐标
    x = (u_coords - cx) * depths / fx
    y = (v_coords - cy) * depths / fy
    points = np.vstack((x, y, depths)).T

    # 转换为Open3D点云
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    
    # 如果有RGB图像，则为点云设置颜色
    if rgb_image is not None:
        colors = rgb_image[v_coords, u_coords][:, ::-1] / 255.0  # BGR to RGB and normalize
        pcd.colors = o3d.utility.Vector3dVector(colors)

    return pcd

def load_pose_matrix(pose_filename):
    """加载相机位姿矩阵"""
    return np.load(pose_filename)

def visualize(geometries_to_draw):
    """可视化点云和相机位姿"""
    # 可视化所有的点云和相机位姿
    o3d.visualization.draw_geometries(geometries_to_draw)


def main():
    # 设置文件路径
    data_root_dir = "/home/yutian/ros2_ws/camera_data"
    num_frames = 1000  # 假设有1000帧

    # 使用类来处理轨迹
    trajectory_visualizer = TrajectoryVisualizer(data_root_dir, num_frames)
    trajectory_visualizer.load_poses()
    
    # 获取轨迹的可视化几何体
    geometries_to_draw = trajectory_visualizer.get_trajectory_geometries()
    camera_poses = trajectory_visualizer.camera_poses

    # 加载相机信息
    camera_info_filename = os.path.join(data_root_dir, "camera_info.json")
    camera_info = load_camera_info(camera_info_filename)

    # 创建一个大的点云来聚合所有帧
    combined_pcd = o3d.geometry.PointCloud()

    # 加载并处理每一帧的数据
    print("Processing frames to generate point cloud...")
    for i in tqdm.tqdm(range(len(camera_poses))):
        rgb_filename = os.path.join(data_root_dir, "color", f"{i}.png")
        depth_filename = os.path.join(data_root_dir, "depth", f"{i}.npy")
        
        if not os.path.exists(rgb_filename) or not os.path.exists(depth_filename):
            continue

        # 加载RGB图像
        rgb_image = load_rgb_image(rgb_filename)
        # 加载点云（每帧采样1000个点）
        pcd = load_point_cloud(depth_filename, camera_info, rgb_image, num_points=1000)
        
        # 将点云从相机坐标系转换到世界坐标系
        camera_pose = camera_poses[i]
        pcd.transform(camera_pose)
        
        # 将当前帧的点云添加到总点云中
        combined_pcd += pcd

    geometries_to_draw.append(combined_pcd)

    # 可视化相机位姿轨迹和聚合的点云
    if geometries_to_draw:
        print("Visualizing camera trajectory and combined point cloud...")
        visualize(geometries_to_draw)
    else:
        print("No geometries to visualize.")

if __name__ == "__main__":
    main()
