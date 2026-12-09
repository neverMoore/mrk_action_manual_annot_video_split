"""
estimate relative pose between camera and man.
"""

import numpy as np
import cv2
from scipy.spatial.transform import Rotation as R
import sys
from pathlib import Path
p = Path(__file__).resolve().parent
sys.path.insert(0, str(p))
from PoseEstimate import PoseLandMarker

class HumanPose:
    """
    """
    def __init__(self, camera=None, im_shape=[1080, 1920]): # im_shape: height, width
        self.camera = camera
        self.camera_pose = [0, 0, 0] # pitch, yaw, roll
        self.im_shape = im_shape
        # compute
        self._pitch, self._yaw, self._roll = 0,0,0
        self.rotation_mtx = []
        self.rvec = np.zeros((3,1))
        self.transl = np.zeros((3,1))
    
    @staticmethod
    def _solve(world_pose, image_pose, camera):
        dist_coeffs = np.zeros((4,1))
        camera = np.array(
            [
                [camera['fx'], 0, camera['cx']],
                [0, camera['fy'], camera['cy']],
                [0 , 0, 1]
            ], dtype=np.float64
        )
        success, rvec, tvec = cv2.solvePnP(world_pose, image_pose, camera, dist_coeffs, flags=cv2.SOLVEPNP_SQPNP)
        if success:
            return rvec, tvec
        else:
            RuntimeWarning("solve failed")
            return None, None
    @staticmethod
    def _create_orthographic_camera():
        orithographic_rot = np.hstack((np.eye(3), np.zeros((3,1)))) # 3x4, dropout the z .
        return orithographic_rot

    def solve_pose(self, frame_landmarks, landmarks_inds):
        pose_landmarks = frame_landmarks.get('pose_landmarks', False)
        world_landmarks = frame_landmarks.get('world_landmarks', False)
        image_pose = []
        world_pose = []
        for ind in landmarks_inds:
            px = pose_landmarks[ind][0] * self.im_shape[1]
            py = pose_landmarks[ind][1] * self.im_shape[0]
            image_pose.append([px, py])
            world_pose.append(world_landmarks[ind][:3])
        image_pose = np.asarray(image_pose)
        world_pose = np.asarray(world_pose) 
        rvec, tvec = self._solve(world_pose, image_pose, self.camera)
        self.rvec, self.tvec = rvec, tvec
        
        rotation_matrix, _ = cv2.Rodrigues(rvec)
        self.rotation_mtx = rotation_matrix
        
        pitch, yaw, roll = R.from_matrix(rotation_matrix).as_euler('xyz', degrees=True)
        self._pitch, self._yaw, self._roll = pitch, yaw, roll
        
        return [pitch, yaw, roll]

    @property
    def pitch(self):
        return self._pitch
    @property
    def yaw(self):
        return self._yaw
    @property
    def roll(self):
        return self._roll
    
    def ortho_project(self, result):
        rot = self._create_orthographic_camera()
        world_landmarks = result['world_landmarks']
        
        if not isinstance(world_landmarks, np.ndarray):
            world_landmarks = np.asarray(world_landmarks)
        if world_landmarks.shape[1] > 3:
            world_landmarks = world_landmarks[:,:3]
        cam_landmarks = (self.rotation_mtx @ world_landmarks.T + self.tvec).T
        
        camera = np.array([
                [self.camera['fx'], 0, self.camera['cx']],
                [0, self.camera['fy'], self.camera['cy']],
                [0 , 0, 1]
            ], dtype=np.float64)
        
        projected_points, _ = cv2.projectPoints(
            cam_landmarks.reshape(-1,1,3),
            np.zeros((3, 1)),
            np.zeros((3, 1)),
            camera,
            np.zeros((4,1))
        )
        projected_points = projected_points.reshape(-1, 2)
        # return np.multiply(projected_points, np.array(self.im_shape[1], self.im_shape[0]))
        return projected_points


if __name__ == '__main__':

    project_root = Path(__file__).resolve().parent.parent
    img_file = project_root / "test/000000017905.jpg"

    cfg_file = Path().cwd().resolve() / 'landmarks/cfg_model.yaml'
    estimator = PoseLandMarker(cfg_file)
    img_arr = cv2.imread(img_file, cv2.IMREAD_UNCHANGED)
    result = estimator(img_arr, draw=False)
    print("~~~~~~~~~~ exstimate from Running over! ~~~~~~~~~~")


    human_pose = HumanPose(estimator.camera, img_arr.shape[:2])
    human_pose.solve_pose(result, [11, 12, 23, 24])
    print("Running result\n\t: roll: %0.2f, yaw: %0.2f, pitch: %0.2f" % (human_pose.roll, human_pose.yaw, human_pose.pitch))
    
    # test orthographic projection.
    projected_points = human_pose.ortho_project(result)
    print(projected_points)
    
    pose_landmarks = result['pose_landmarks'][:,:2]
    pose_landmarks = np.multiply(pose_landmarks, np.array([img_arr.shape[1],img_arr.shape[0]]))
    print(pose_landmarks)
    

