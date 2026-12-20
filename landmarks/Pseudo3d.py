"""
文件用来利用mediapipe输出的pose_landmarks的生成的2D landmarks 计算一个local 3d coordinate, then use it compute the yaw angles
of trunk part of subjects.
the methods just only input the landmarks,and return the computed yaw angle and the revised landmarks.

"""
