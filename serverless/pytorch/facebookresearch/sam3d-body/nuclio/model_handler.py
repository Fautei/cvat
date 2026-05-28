import cv2
import numpy as np
import torch

from sam_3d_body import load_sam_3d_body, SAM3DBodyEstimator
from sam_3d_body.metadata import MHR70_TO_OPENPOSE, OPENPOSE_TO_COCO
from tools.build_fov_estimator import FOVEstimator
from tools.build_detector import HumanDetector
import os

import sys

sys.path.append("/opt/nuclio/sam3dbody/MoGe")
sys.path.append("/opt/nuclio/utils3d")
sys.path.append("/opt/nuclio/pipeline")

class ModelHandler:

    def __init__(
        self,
        labels,
        checkpoint_path = "../sam-3d-body-vith/model.ckpt",
        mhr_path = "../sam-3d-body-vith/assets/mhr_model.pt",
        detector_name = "vitdet",
    ):

        self.labels = labels

        device = (
            torch.device("cuda")
            if torch.cuda.is_available()
            else torch.device("cpu")
        )

        print("DEVICE: ", device)

        model, model_cfg = load_sam_3d_body(
            checkpoint_path,
            device=device,
            mhr_path=mhr_path,
        )

        human_detector = None


        human_detector = HumanDetector(
            name=detector_name,
            device=device,
            path="./"
        )

        self.estimator = SAM3DBodyEstimator(
            sam_3d_body_model=model,
            model_cfg=model_cfg,
            human_detector=human_detector,
        )

    def infer(self, image, threshold):

        """
        Input:
            image: BGR np.ndarray

        Output:
            [
                {
                    "confidence": str,
                    "label": "person",
                    "type": "skeleton",
                    "bbox": [x1, y1, x2, y2],
                    "elements": [...]
                }
            ]
        """
        image = np.array(image)
        height, width = image.shape[:2]

        outputs = self.estimator.process_one_image(
            image,
            bbox_thr=threshold,
            use_mask=False,
        )

        results = []

        for person_data in outputs:

            keypoints_2d = person_data["pred_keypoints_2d"]

            if keypoints_2d is None:
                continue

            # MHR70 -> xyz + visibility
            mhr70_kps = np.concatenate(
                [
                    keypoints_2d,
                    np.ones((keypoints_2d.shape[0], 1)),
                ],
                axis=-1,
            )

            # -----------------------------
            # MHR70 -> OpenPose25
            # -----------------------------

            openpose_kps = np.zeros((25, 3))

            for op_idx, mhr_idx in MHR70_TO_OPENPOSE.items():
                openpose_kps[op_idx] = mhr70_kps[mhr_idx]

            # -----------------------------
            # OpenPose -> COCO17
            # -----------------------------

            coco_kps = np.zeros((17, 3))

            for coco_idx, op_idx in enumerate(OPENPOSE_TO_COCO):
                coco_kps[coco_idx] = openpose_kps[op_idx]

            # -----------------------------
            # valid keypoints
            # -----------------------------

            valid = coco_kps[:, 2] > 0

            if not valid.any():
                continue

            # -----------------------------
            # bbox
            # -----------------------------

            x_min = coco_kps[valid, 0].min()
            y_min = coco_kps[valid, 1].min()

            x_max = coco_kps[valid, 0].max()
            y_max = coco_kps[valid, 1].max()

            bbox = [
                int(x_min),
                int(y_min),
                int(x_max),
                int(y_max),
            ]

            # -----------------------------
            # confidence
            # -----------------------------

            if "bbox_score" in person_data:
                confidence = float(person_data["bbox_score"])
            else:
                confidence = 1.0

            # -----------------------------
            # skeleton elements
            # -----------------------------

            elements = []

            for idx, kp in enumerate(coco_kps):

                x, y, vis = kp

                element = {
                    "label": str(idx+1),
                    "type": "points",
                    "outside": 0 if vis > 0 else 1,
                    "points": [
                        float(x),
                        float(y),
                    ],
                    "confidence": str(float(vis)),
                }

                elements.append(element)

            skeleton = {
                "confidence": str(confidence),
                "label": "body",
                "type": "skeleton",
                "bbox": bbox,
                "elements": elements,
            }

            results.append(skeleton)

        return results
