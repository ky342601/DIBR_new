import cv2
import numpy as np
import torch
import face_alignment
from torchvision.utils import save_image

class FaceChecker:
    def __init__(self, device='cuda'):
        self.device = device
        self.fa = face_alignment.FaceAlignment(face_alignment.LandmarksType.TWO_D, flip_input=False, face_detector="sfd", device=device)
    
    def get_face_mask(self, img):
        '''
        Args:
            img: The input images batch (B, C, H, W), dtype=uint8, [0, 255] or dtype=float32, [0.0, 1.0]
        Return:
            mask: The output faces mask [0, 1] dtype=float tensor (B, 1, H, W)
        '''

        if torch.max(img) <= 1:
            img = img * 255
        assert 0 <= torch.min(img) <= torch.max(img) <= 255.0
        B, C, H, W = img.shape

        kps = self.fa.get_landmarks_from_batch(img)
        mask = np.zeros((B, 1, H, W), dtype=np.uint8)

        for b, kp in enumerate(kps):
            kp = np.round(kp).astype(np.int32)
            for i in range(0, kp.shape[0], 68):
                hull = cv2.convexHull(kp[i: i+68])
                cv2.fillConvexPoly(mask[b, 0, :, :], hull, 255)

        return torch.from_numpy(mask.astype(bool)).float().to(device=self.device)
        
