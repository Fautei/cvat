# Copyright (C) CVAT.ai Corporation
#
# SPDX-License-Identifier: MIT

import cv2
import numpy as np
import onnxruntime as ort


class ModelHandler:
    def __init__(self, labels):
        self.model = None
        self.load_network(model="yolo26-pose-960.onnx")
        self.labels = labels

    def load_network(self, model):
        device = ort.get_device()
        cuda = True if device == "GPU" else False
        try:
            providers = (
                ["CUDAExecutionProvider", "CPUExecutionProvider"]
                if cuda
                else ["CPUExecutionProvider"]
            )
            so = ort.SessionOptions()
            so.log_severity_level = 3

            self.model = ort.InferenceSession(model, providers=providers, sess_options=so)
            self.output_details = [i.name for i in self.model.get_outputs()]
            self.input_details = [i.name for i in self.model.get_inputs()]
        except Exception as e:
            raise Exception(f"Cannot load model {model}: {e}")

    def letterbox(
        self, im, new_shape=(960, 960), color=(114, 114, 114), auto=True, scaleup=True, stride=32
    ):
        # Resize and pad image while meeting stride-multiple constraints
        shape = im.shape[:2]  # current shape [height, width]
        if isinstance(new_shape, int):
            new_shape = (new_shape, new_shape)

        # Scale ratio (new / old)
        r = min(new_shape[0] / shape[0], new_shape[1] / shape[1])
        if not scaleup:  # only scale down, do not scale up (for better val mAP)
            r = min(r, 1.0)

        # Compute padding
        new_unpad = int(round(shape[1] * r)), int(round(shape[0] * r))
        dw, dh = new_shape[1] - new_unpad[0], new_shape[0] - new_unpad[1]  # wh padding

        if auto:  # minimum rectangle
            dw, dh = np.mod(dw, stride), np.mod(dh, stride)  # wh padding

        dw /= 2  # divide padding into 2 sides
        dh /= 2

        if shape[::-1] != new_unpad:  # resize
            im = cv2.resize(im, new_unpad, interpolation=cv2.INTER_LINEAR)
        top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
        left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
        im = cv2.copyMakeBorder(
            im, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color
        )  # add border
        return im, r, (dw, dh)

    def _infer(self, inputs: np.ndarray):
        try:
            img = cv2.cvtColor(inputs, cv2.COLOR_BGR2RGB)

            image = img.copy()

            image, ratio, dwdh = self.letterbox(
                image,
                auto=False,
                new_shape=(960, 960),
            )

            image = image.transpose((2, 0, 1))
            image = np.expand_dims(image, 0)
            image = np.ascontiguousarray(image)

            im = image.astype(np.float32)
            im /= 255.0

            inp = {self.input_details[0]: im}
            detections = self.model.run(self.output_details, inp)[0][0]

            results = []

            boxes_xywh = []
            scores_list = []

            for det in detections:

                score = float(det[4])

                if score < 0.4:
                    continue

                x1, y1, x2, y2 = det[:4]

                boxes_xywh.append([
                    int(x1),
                    int(y1),
                    int(x2 - x1),
                    int(y2 - y1),
                ])

                scores_list.append(score)

            indices = cv2.dnn.NMSBoxes(
                boxes_xywh,
                scores_list,
                score_threshold=0.4,
                nms_threshold=0.5,
            )

            for idx in indices.flatten():

                det = detections[idx]

                score = float(det[4])

                if score <= 0:
                    continue

                cls_id = int(det[5])

                # bbox
                box = det[:4].copy()

                box -= np.array(dwdh * 2)
                box /= ratio

                x1, y1, x2, y2 = box.round().astype(np.int32)

                # keypoints
                kpts = det[6:].reshape(-1, 3).copy()

                keypoints = []
                keypoint_scores = []

                for kp in kpts:

                    x, y, kp_score = kp

                    x = (x - dwdh[0]) / ratio
                    y = (y - dwdh[1]) / ratio

                    keypoints.append([float(x), float(y)])
                    keypoint_scores.append(float(kp_score))

                results.append(
                    {
                        "bbox": [x1, y1, x2, y2],
                        "bbox_score": score,
                        "category_id": cls_id,
                        "keypoints": keypoints,
                        "keypoint_scores": keypoint_scores,
                    }
                )

            return results

        except Exception as e:
            print(e)

    def infer(self, image, threshold):
        image = np.array(image)
        image = image[:, :, ::-1].copy()

        detections = self._infer(image)

        results = []
        if detections:
            for pred_instance in detections:

                for label in self.labels:
                    cls_id = pred_instance["category_id"]
                    keypoints = pred_instance["keypoints"]
                    keypoint_scores = pred_instance["keypoint_scores"]

                    skeleton = {
                        "confidence": str(pred_instance["bbox_score"]),
                        "label": label["name"],
                        "type": "skeleton",
                        "elements": [
                            {
                                "label": element["name"],
                                "type": "points",
                                "outside": (
                                    0
                                    if threshold < keypoint_scores[element["id"]]
                                    else 1
                                ),
                                "points": [
                                    float(keypoints[element["id"]][0]),
                                    float(keypoints[element["id"]][1]),
                                ],
                                "confidence": str(
                                    keypoint_scores[element["id"]]
                                ),
                            }
                            for element in label["sublabels"]
                        ],
                    }

                    if not all(
                        [element["outside"] for element in skeleton["elements"]]
                    ):
                        results.append(skeleton)

        return results