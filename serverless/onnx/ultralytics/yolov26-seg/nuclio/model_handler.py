# Copyright (C) CVAT.ai Corporation
#
# SPDX-License-Identifier: MIT

import cv2
import numpy as np
import onnxruntime as ort


def to_cvat_mask(box: list, mask):
    xtl, ytl, xbr, ybr = box
    flattened = mask[ytl : ybr + 1, xtl : xbr + 1].flat[:].tolist()
    flattened.extend([xtl, ytl, xbr, ybr])
    return flattened

class ModelHandler:
    def __init__(self, labels):
        self.model = None
        self.load_network(model="yolo26-seg-960.onnx")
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

    def _infer(self, inputs: np.ndarray, conf_thres=0.5):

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

            outputs = self.model.run(self.output_details, inp)

            detections = outputs[0][0]
            protos = outputs[1][0]

            results = []

            boxes_xywh = []
            scores_list = []
            filtered = []

            # confidence filtering
            for det in detections:

                score = float(det[4])

                if score < conf_thres:
                    continue

                x1, y1, x2, y2 = det[:4]

                boxes_xywh.append([
                    int(x1),
                    int(y1),
                    int(x2 - x1),
                    int(y2 - y1),
                ])

                scores_list.append(score)
                filtered.append(det)

            # NMS
            indices = cv2.dnn.NMSBoxes(
                boxes_xywh,
                scores_list,
                conf_thres,
                0.5,
            )

            if len(indices) == 0:
                return []

            for idx in indices.flatten():

                det = filtered[idx]

                box = det[:4].copy()

                box -= np.array(dwdh * 2)
                box /= ratio

                x1, y1, x2, y2 = box.round().astype(np.int32)

                score = float(det[4])
                cls_id = int(det[5])

                mask_coeffs = det[6:]

                # build mask
                mask = np.dot(mask_coeffs, protos.reshape(32, -1))
                mask = mask.reshape(protos.shape[1:])

                mask = 1 / (1 + np.exp(-mask))

                # resize mask to model input
                mask = cv2.resize(
                    mask,
                    (960, 960),
                    interpolation=cv2.INTER_LINEAR,
                )

                # remove padding
                dw, dh = dwdh

                x_start = int(dw)
                y_start = int(dh)

                x_end = int(960 - dw)
                y_end = int(960 - dh)

                mask = mask[y_start:y_end, x_start:x_end]

                # resize to original image
                mask = cv2.resize(
                    mask,
                    (inputs.shape[1], inputs.shape[0]),
                    interpolation=cv2.INTER_LINEAR,
                )

                binary_mask = (mask > 0.5).astype(np.uint8)
                binary_mask_uint8 = (binary_mask * 255).astype(np.uint8)

                contours, _ = cv2.findContours(
                    binary_mask_uint8,
                    cv2.RETR_EXTERNAL,
                    cv2.CHAIN_APPROX_SIMPLE,
                )

                if not contours:
                    continue

                # largest contour
                contour = max(contours, key=cv2.contourArea)

                # polygon approximation
                epsilon = 0.002 * cv2.arcLength(contour, True)

                contour = cv2.approxPolyDP(
                    contour,
                    epsilon,
                    True,
                )

                if len(contour) < 3:
                    continue

                polygon = contour.reshape(-1, 2).ravel().tolist()
                polygon = [
                    float(x)
                    for x in contour.reshape(-1, 2).ravel()
                ]

                cvat_mask = to_cvat_mask(
                    [int(x1), int(y1), int(x2), int(y2)],
                    binary_mask_uint8,
                )

                results.append(
                    {
                        "bbox": [int(x1), int(y1), int(x2), int(y2)],
                        "score": score,
                        "class_id": cls_id,
                        "polygon": polygon,
                        "mask": cvat_mask,
                    }
                )

            return results

        except Exception as e:
            print(e)

    def infer(self, image, threshold=0.5):

        image = np.array(image)
        image = image[:, :, ::-1].copy()

        h, w, _ = image.shape

        detections = self._infer(image, threshold)

        results = []

        for det in detections:
            obj_class = det["class_id"]

            results.append(
                {
                    "confidence": str(det["score"]),
                    "label": self.labels.get(obj_class, "unknown"),
                    "points": det["polygon"],
                    "mask": det["mask"],
                    "type": "mask",
                }
            )

        return results