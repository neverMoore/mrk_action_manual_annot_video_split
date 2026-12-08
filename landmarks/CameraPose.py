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
        self.im_shape = im_shape
    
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
        rotation_matrix, _ = cv2.Rodrigues(rvec)
        pitch, yaw, roll = R.from_matrix(rotation_matrix).as_euler('zxy', degrees=True)
        return [pitch, yaw, roll]

    def an_angles(self):
        return 0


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

