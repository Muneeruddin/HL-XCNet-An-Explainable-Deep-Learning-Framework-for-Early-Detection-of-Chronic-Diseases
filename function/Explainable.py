
from glob import glob
import cv2
import numpy as np
from pytorch_grad_cam import (GradCAMPlusPlus)
from pytorch_grad_cam import GuidedBackpropReLUModel
from pytorch_grad_cam.utils.image import (show_cam_on_image, deprocess_image, preprocess_image)
from torchvision import models
resnet50_model = models.resnet50()

def Guided_Propagation_Model_00(rgb_img, CAM_Model=None):
    resnet101_model = models.resnet101()
    target_layers = [resnet101_model.layer4]
    rgb_img = rgb_img[:, :, ::-1]
    rgb_img = np.float32(rgb_img) / 255
    input_tensor = preprocess_image(rgb_img,
                                    mean=[0.485, 0.456, 0.406],
                                    std=[0.229, 0.224, 0.225])
    targets = None
    cam_algorithm = CAM_Model
    with cam_algorithm(model=resnet101_model,
                       target_layers=target_layers,
                       use_cuda=False) as cam:
        cam.batch_size = 32
        grayscale_cam = cam(input_tensor=input_tensor,
                            targets=targets,
                            aug_smooth=False,
                            eigen_smooth=False)

        grayscale_cam = grayscale_cam[0, :]

        cam_image = show_cam_on_image(rgb_img, grayscale_cam, use_rgb=True)
        cam_image = cv2.cvtColor(cam_image, cv2.COLOR_RGB2BGR)
    gb_model = GuidedBackpropReLUModel(model=resnet101_model, use_cuda=False)
    gb = gb_model(input_tensor, target_category=None)
    cam_mask = cv2.merge([grayscale_cam, grayscale_cam, grayscale_cam])
    cam_gb = deprocess_image(cam_mask * gb)
    return cam_gb

def Model__(rgb_img, CAM_Model=None):
    # Define target layers
    target_layers = [resnet50_model.layer4] # Base Model
    rgb_img = rgb_img[:, :, ::-1]
    rgb_img = np.float32(rgb_img) / 255
    input_tensor = preprocess_image(rgb_img,
                                    mean=[0.485, 0.456, 0.406],
                                    std=[0.229, 0.224, 0.225])
    targets = None
    cam_algorithm = CAM_Model # CAM Algorithm
    with cam_algorithm(model=resnet50_model,
                       target_layers=target_layers
                       ) as cam:
        cam.batch_size = 32
        grayscale_cam = cam(input_tensor=input_tensor,
                            targets=targets,
                            aug_smooth=False,
                            eigen_smooth=False)

        grayscale_cam = grayscale_cam[0, :]
        # , use_cuda = False
        # Show CAM on image
        cam_image = show_cam_on_image(rgb_img, grayscale_cam, use_rgb=True)
        cam_image = cv2.cvtColor(cam_image, cv2.COLOR_RGB2BGR)
    gb_model = GuidedBackpropReLUModel(model=resnet50_model, use_cuda=False)
    # Guided Backpropagation Model
    gb = gb_model(input_tensor, target_category=None)
    # Merge all Outputs
    cam_mask = cv2.merge([grayscale_cam, grayscale_cam, grayscale_cam]) ## Merge all Outputs
    cam_gb = deprocess_image(cam_mask * gb)
    return cam_gb

def Explainable(image):
    explainable = Model__(image, CAM_Model=GradCAMPlusPlus)
    return explainable


