# Visual Analysis for Moving Vehicles (VAMV)

> This document has been generated using [pandoc](https://pandoc.org). The original documentation can be found in the [docs](docs) directory.

**Image Analysis and Computer Vision, A.Y. 2023/2024**\
Professor Vincenzo Caglioti

**Authors:** Alessandro De Luca and Davide Grazzani, Politecnico di Milano

## 1. Introduction

The ability to accurately detect and localize vehicles in three-dimensional space using a <ins>single view non-calibrated static camera</ins> has grown in importance for a wide range of applications, including traffic monitoring, surveillance, and in general for the development of smart cities.\
This project aims to develop a system that can detect, track, classify and localize vehicles starting from a video stream acquired by a *"generic"* static camera, such as a surveillance one. It’s important to note that, meanwhile a calibrated camera is not required, the calibration of the camera is a fundamental step that needs to be performed *"manually"* as it will be described in this paper.

<p align="center" id="fig-1">
  <img src="docs/images/camera_3d_view.png" alt="3d car detection and tracking, camera view">
  <br><em>Figure 1: 3d car detection and tracking, camera view</em>
</p>

<p align="center" id="fig-2">
  <img src="docs/images/bird_view.png" width="50%" alt="3d car detection and tracking, camera view">
  <br><em>Figure 2: 3d car detection and tracking, camera view</em>
</p>

## 2. State of the Art

The challenges tackled by the project require a diverse set of techniques, which can be grouped into three main categories:

1.  Detection, Tracking and Classification
2.  Camera Calibration
3.  3D Reconstruction

### 2.1. Detection, Tracking and Classification

For what concerns detection, tracking and classification the state of the art leverages deep learning techniques, particularly convolutional neural networks. For object detection and tracking `YOLO` has set new benchmarks for speed and precision. Instead, for object classification CNNs like `EfficientNet` and `ConvNeXtXLarge` are pushing the boundaries of accuracy and efficiency.

### 2.2. Camera Calibration

The problem of camera calibration is addressed in two main ways:

- **Zhang’s calibration method:** The most used method to solve the camera calibration problem, it uses multiple images of a planar checkerboard pattern to estimate both intrinsic and extrinsic camera parameters. It involves detecting checkerboard corners in each image, computing homographies, and then deriving an initial parameter estimate, and then refines it to reduce the reprojection error.
- **Self-Calibration:** it uses multiple images of a scene or moving objects within the scene to estimate the camera’s intrinsic and extrinsic parameters. The key idea is that, even without explicit knowledge of the scene geometry, the camera parameters can be inferred from the relationships between different views.

### 2.3. 3D Reconstruction

The project of 3D reconstruction on the other hand has 3 main techniques:

- **Stereo Vision:** process where the estimation of the pose of an object is computed using the pixel disparity of two images of the same scene, taken by identical cameras at a known distance called baseline
- **Structure from Motion:** technique in which from a series of 2D images taken from different viewpoints, it simultaneously estimates camera parameters and the 3D coordinates of scene points by analyzing feature correspondences across images.
- **Deep Learning:** in the context of monocular depth estimation, convolutional neural networks paired with transformer have been used to produce depthmaps given a single image of a scene

## 3. Project Overview

In this section all techniques and methodologies used in the project will be briefly described.\
In particular, a focus will be given on the interaction of such techniques and methodologies in order to achieve the final goal of this project.

1.  The first challenge to overcome is how to detect and track observed cars in a generic video stream. In order to achieve this step `YOLOv8` ([1](#ref-1), [2](#ref-2)) from Ultralytics has been used. `YOLO` is a neural network (NN) model that permits to execute a fast real-time object detection and image segmentation. This allow us to gather a bounding box, with the associated segmentation information, for each car in every single frame of the video without loosing correlation between frames, thanks to the tracking feature of this model. See more in section [5](#5-car-detection--tracking)
2.  The next step involved dimension estimation of each detected car. This has been achieved by analyzing each bounding box found by YOLO. In particular, two methodologies have been utilized:
    - *Dimension estimation by classification*: for this technique a custom convolutional neural network (CNN) has been trained on 12 different vehicles. Upon successful recognition car’s spatial dimension are fetched from a database. See more at section [8](#8-car-classification)
    - *Dimension estimation with 3d bounding box and Perspective-n-Point ([4](#ref-4))*: another methodology used in case of an unknown car (not recognized by classification) has been develop. In this case a 3d bounding box (see more at section [6](#6-3d-bounding-box)) is built upon YOLO’s original bounding box[^1]. After a successful 3d reconstruction it’s then possible to estimate dimension for the base of the car (width and length) thanks to P-n-P[^2] (see section [7](#7-perspective-n-point))
3.  The last step involves a re-run of YOLO model. During this second and last iteration of the NN, the original stream is annotated with the labels associated to each car, the 3d bounding box is drawn and the extracted dimensions are available as output. In figure [1](#fig-1) is possible to see the output of a stream video taken from Abbey Road (United Kingdom), meanwhile in figure [2](#fig-2) is possible to check out the reconstructed bird-view of the same frame.

## 4. Camera Calibration

The camera calibration matrix, also known as Intrinsic parameters matrix, is a fundamental element for the 3D reconstruction of an object. Although there are automatic algorithms that compute this matrix, they need access to the real camera, and considering that the whole project has been developed using a video from the CCTV camera placed in the UK it was impossible for us to access the camera. Thus the matrix K had to be estimated using geometry. By finding three vanishing points related to orthogonal directions it is possible to reconstruct the matrix K. In order to solve this point some assumptions were made on the scene, with varying degrees of correctness:

1.  The road is completely flat and is at the same elevation as the sidewalk
2.  The principal point lies in the middle of the image
3.  Skewness is 0 in the Intrinsic Parameter Matrix

From these assumptions we have developed three ways to detect the three vanishing points **EQUAZIONE USATA PER TROVARE K**

### 4.1. Automatic Line detection with manual selection

The first method developed implements standard Image Analysis methods to extract lines from the image. The extraction of lines was executed on specific regions of interest over the image in order to reduce the number of the detected lines and keep only the most important ones. After the detection, a manual selection was done in order to choose the most fitting ones. The steps taken were:

1.  Turn image into gray scale
2.  Equalize the histogram
3.  Apply Gaussian Blur to get rid of the noise
4.  Binarize the image by applying a threshold
5.  Use Canny edge detection
6.  Divide the whole image into 4 region of interest
7.  Apply Hough transform over each region of interest

<p align="center" id="fig-3">
  <img src="docs/images/RO_in_line_detection.png" alt="Edge detection over each ROI and line detection result (1 of 2)">
  <img src="docs/images/ROI_in_line_detection_result.png" alt="Edge detection over each ROI and line detection result (2 of 2)">
  <br><em>Figure 3: Edge detection over each ROI and line detection result</em>
</p>

``` math
K = \begin{pmatrix}
    2.18841680 \times 10^{3} & 0.00000000 & 8.48358270 \times 10^{2} \\
    0.00000000 & 2.18841680 \times 10^{3} & 8.23125401 \times 10^{2} \\
    0.00000000 & 0.00000000 & 1.00000000
\end{pmatrix}
\tag{1}
```

### 4.2. Manual line detection with geometric construction of third line

For the second method we manually selected the points belonging to each line, specifically we selected only the points along the road, that would intersect at vanishing point Vx, and the points perpendicular to the road that would intersect at Vz. Once Vx and Vz were found, we leveraged the assumption that the principal point was located at the center of the image, along with the fact that the principal point serves as the orthocenter of the triangle formed by the three orthogonal vanishing points, to construct the third vanishing point Vy.

<p align="center" id="fig-4">
  <img src="docs/images/lines_with_P.png" alt="Detected lines and Principal Point">
  <br><em>Figure 4: Detected lines and Principal Point</em>
</p>

``` math
K = \begin{pmatrix} 1.46908553 \times 10^3 & 0.00000000 & 6.40000000 \times 10^2 \\ 0.00000000 & 1.46908553 \times 10^3 & 3.28000000 \times 10^2 \\ 0.00000000 & 0.00000000 & 1.00000000 \end{pmatrix}
\tag{2}
```

### 4.3. Vanishing point extraction from bird eye view image

The third approach was directly inspired by [10](#ref-10). In this paper the authors utilized a satellite image to approximate a bird’s-eye view of the road. We determined the homography that maps our image to the satellite view and then re-projected the vanishing points Vx and Vy from the satellite image back onto the video frame. Subsequently, we again applied the assumption that the principal point is at the center of the image and followed the same geometric construction to derive Vz

<p align="center" id="fig-5">
  <img src="docs/images/hom_from_sat.png" alt="Transformation from projective to BEV">
  <br><em>Figure 5: Transformation from projective to BEV</em>
</p>

<p align="center" id="fig-6">
  <img src="docs/images/superimpose.png" width="60%" alt="Superimposition of Homography and BEV">
  <br><em>Figure 6: Superimposition of Homography and BEV</em>
</p>

``` math
K = \begin{bmatrix}
1634 & 0 & 640 \\
0 & 1634 & 328 \\
0 & 0 & 1
\end{bmatrix}
\tag{3}
```

## 5. Car Detection & Tracking

As stated early, the choice of a robust and stable car detection and tracking model is a non-trivial task, as this model would represent the *"backbone"* of the entire analysis of the video stream. Good detection and tracking features are essential since the majority of other presented techniques relies on goodness of bounding box (for what concerns the dimension estimation of the car in a specific frame) and the goodness of the tracking ( in particular to offer stable and coherent predictions of the car type and its localization during time). For this reasons, the larger and latest model from Ultralytics, `yolov8x-seg` has been chosen.

<p align="center" id="fig-7">
  <img src="docs/images/yolov8-architecture.jpg" alt="YOLOv8 model structure">
  <br><em>Figure 7: YOLOv8 model structure</em>
</p>

The detailed architecture of YOLO, shown in the figure [7](#fig-7), consists of:

- **Backbone**: designed with convolutional layers and `C2f`[^3] modules, aiming for efficient feature extraction
- **Head**: utilizes `Concat` and `Upsample` layers, facilitating multi-scale detection by merging features from different stages

<p align="center" id="fig-8">
  <img src="docs/images/yolov8-comparison-plots.png" alt="YOLOv8 different models: size and performance comparison">
  <br><em>Figure 8: YOLOv8 different models: size and performance comparison</em>
</p>

Ultralytics offers different sizes of YOLO ([3](#ref-3)) that differs in the number of parameters, hence on the performance. When choosing the right model that could fit best, we opt for best precision at the expense of performance. This selection is justifiable considering the nature of the project itself, that it’s not going to offer any real-time feature ( in figure [8](#fig-8) different sizes of YOLO) and the need to obtain clear and precises contours[^4]. This contours are fundamental for the construction of the 3D bounding box and for the classification of the car ( more in sections [6](#6-3d-bounding-box) and [8](#8-car-classification) respectively ). In figures [9](#fig-9) and [10](#fig-10) it’s possible to appreciate the constructed bounding box and the extracted segmentation.

<p align="center" id="fig-9">
  <img src="docs/images/car_detection_and_tracking.png" alt="YOLO’s 2d bounding box">
  <br><em>Figure 9: YOLO’s 2d bounding box</em>
</p>

<p align="center" id="fig-10">
  <img src="docs/images/car_segmentation.png" width="30%" alt="YOLO’s segmentation">
  <br><em>Figure 10: YOLO’s segmentation</em>
</p>

## 6. 3D bounding box

The most challenging aspect of this project was to correctly estimate the space occupied by the car from a monocular image. As we know it is impossible to reconstruct a 3D pose from a single view camera. We decided to simplify the problem to approximate a car with the 3D bounding box that encloses it. In order to find the image of the 3D bounding box we used the geometric method described in [9](#ref-9). This method uses some geometrical assumption that apply in our case as well, such as the fact that the cars drive along the direction of a vanishing point (in our case Vx) and that the vanishing point lies either above or below the cars (in our case above). Once this assumptions were verified we could implement the algorithm described.

### 6.1. Description of the algorithm

#### 6.1.1 Image transformation

The first step is to map the image into an affine one where only two of the three vanishing points form 90° angles, the best way, as described by the paper, is to correct Vz-Vy by mapping a region enclosed in lines along this directions into a square of arbitrary dimensions [11](#fig-11)

<p align="center" id="fig-11">
  <img src="docs/images/warped%20bounding%20box.png" alt="Original image and warped image with bounding box">
  <br><em>Figure 11: Original image and warped image with bounding box</em>
</p>

#### 6.1.2 Computation of the c parameter

Once the image is transformed with the affinity found in the previous point, we can proceed with the computation of the parameter c which is used for the reconstruction of the 3D bounding box. The parameter c is the ratio between the height of the front side of the 3D bounding box and the height of the 2D bounding box found by the object detector as the 3D bounding box has to be inside of the 2D bounding box. To compute c we first isolate the object in the scene and apply the affinity. Then we compute its contour and find the two tangency lines from Vx to the contour[12](#fig-12).

<p align="center" id="fig-12">
  <img src="docs/images/tangency%20points.png" width="50%" alt="Tangency points found in the sample image">
  <br><em>Figure 12: Tangency points found in the sample image</em>
</p>

Each of the tangency lines produces a possible candidate for c as shown in figure [13](#fig-13):

- If the tangency line interesects the 2D bounding box in a vertical edge, then c is computed as
  ``` math
  c = \frac{\text{height until intersection}}{\text{height of 2D bounding box}}
  ```
- If the tangecy line intersects the 2D bounding box in the bottom edge, a vertical line from the intersection point is drawn, a line going from Vx to the closest top corner of the 2D bounding box is drawn, and the intersection point is taken to compute the height_until_intersection described in the previous point

<p align="center" id="fig-13">
  <img src="docs/images/3d%20bounding%20box%20estimation%20procedure_2%201.png" alt="Process to estimate value of c">
  <br><em>Figure 13: Process to estimate value of c</em>
</p>

Although the paper suggests using the largest c that yields the largest 3D bounding box, we decided to use the smallest as it produced better results in our video

#### 6.1.3 Reconstruction of the 3D bounding box

Once the c parameter is computed,we can build the 8 corners of the 3D bounding box in the affine image. The computation of the corners is dependant on the position of the vanishing point Vx with respect to the cars, as Vx is placed on the right the computation will start by considering the left vertical edge of the 2D bounding box, the whole process is illustrated in Figure [14](#fig-14)

- Front left top corner: point along the left vertical side of the 2D bounding box at height
  ``` math
  c \times \text{height of 2D bounding box}
  ```
- Front left bottom corner: is the bottom corner of the 2D bounding box along the aforementioned vertical edge
- Back left top corner: is the point that intersect the top edge of the 2D bounding box with the line that connects Vx with the front left top corner
- Back left bottom corner: is the point of intersection between the line that connects Vx with the front left bottom corner and the vertical line that passes through the back left top corner
- Back right top corner: is the right top corner of the 2D bounding box
- Front right top corner: is the point of intersection between the line that connects Vx with the back right top corner and the horizontal line that passes at height c
- Front right bottom corner : is the point of intersection between the bottom edge of the 2D bounding box and the vertical line that passes through the front right top corner
- Back right bottom corner: is the point of intersection between the right vertical edge of the 2D bounding box and the line that connects Vx with the front right bottom corner

<p align="center" id="fig-14">
  <img src="docs/images/3d%20bounding%20box%20estimation%20procedure%201.png" alt="Steps to build the 8 corners of the 3D bounding box from 2D bounding box and parameter c">
  <br><em>Figure 14: Steps to build the 8 corners of the 3D bounding box from 2D bounding box and parameter c</em>
</p>

Once we have the 8 points of the 3D bounding box in the affine image we just have to use the inverse of the homography to reproject them in the original image as shown in Figure [15](#fig-15)

<p align="center" id="fig-15">
  <img src="docs/images/3d%20bounding%20box%20complete.png" alt="Results of 3D bounding box construction">
  <br><em>Figure 15: Results of 3D bounding box construction</em>
</p>

## 7. Perspective-n-Point

The well knonwn Perspective-n-Point algorithm allows to compute the Extrinsic parameter matrix, composed of the rotation matrix R and the translation vector t from 4 correspondances between world points and image points. We decided to consider the four corners of the crosswalk, the world coordinates were measured via the measuring tool provided by Gooogle Earth, this resulted in a total width of 7m and a height of 3.5m, then by placing the world coordinates as illustrated in figure [16](#fig-16) and finding the respective points in the imgage we were able to solve the PnP problem and obtain R and t. From the extrinsic and intrinsic parameters matrices we are able to reconstruct the 3D pose of any point in the image given their world height z_world, by assuming that all road points lie on the same plane and that the bottom points of the 3D bounding box are in contact with the road, we are able to reconstruct the 3D world coordinates of the bottom side of the 3D bounding box.\
The equation that projects World Points onto the image plane is:

``` math
s \begin{pmatrix} u \\ v \\ 1 \end{pmatrix} =
\begin{pmatrix}
f_x & 0 & c_x \\
0 & f_y & c_y \\
0 & 0 & 1
\end{pmatrix}
\begin{pmatrix}
r_{11} & r_{12} & r_{13} & t_1\\
r_{21} & r_{22} & r_{23} & t_2 \\
r_{31} & r_{32} & r_{33} & t_3
\end{pmatrix}
\begin{pmatrix}
X_{world} \\ Y_{world} \\ Z_{world} \\ 1
\end{pmatrix}
\tag{4}
```

By considering that Z_world = 0 the equation is reduced to:

``` math
s \begin{pmatrix} u \\ v \\ 1 \end{pmatrix} =
\begin{pmatrix}
f_x & 0 & c_x \\
0 & f_y & c_y \\
0 & 0 & 1
\end{pmatrix}
\begin{pmatrix}
r_{11} & r_{12} & t_1\\
r_{21} & r_{22} &  t_2 \\
r_{31} & r_{32} & t_3
\end{pmatrix}
\begin{pmatrix}
X_{world} \\ Y_{world} \\ 1
\end{pmatrix}
\tag{5}
```

which is invertible and thus we can obtain X_world and Y_world by:

``` math
\begin{pmatrix}
X_{world\_h} \\ Y_{world\_h} \\ W_{world\_h}
\end{pmatrix} =
\begin{pmatrix}
f_x & 0 & c_x \\
0 & f_y & c_y \\
0 & 0 & 1
\end{pmatrix}^{-1}
\begin{pmatrix}
r_{11} & r_{12} & t_1 \\
r_{21} & r_{22} & t_2 \\
r_{31} & r_{32} & t_3
\end{pmatrix}^{-1}
\begin{pmatrix} u \\ v \\ 1 \end{pmatrix}
\tag{6}
```

<a id="eq-7"></a>To obtain the real world coordinates for X and Y we just have to divide by $`W_{world\_h}`$

``` math
\begin{pmatrix}
X_{world} \\ Y_{world}
\end{pmatrix} =
\begin{pmatrix}
X_{world\_h}/W_{world\_h} \\ Y_{world\_h}/W_{world\_h}
\end{pmatrix}
\tag{7}
```

<p align="center" id="fig-16">
  <img src="docs/images/world%20coordinates.png" alt="World reference frame and selected points for PnP">
  <br><em>Figure 16: World reference frame and selected points for PnP</em>
</p>

To evaluate the PnP algorithm we used the reprojection error. We sampled the x coordinate of the world frame from -1 to +8 (approximately the width of the road) for 50 samples and the y coordinate of the world frame from 0 to -20 for 100 samples. These points were then projected on the image via the projection matrix P, and then reprojected in the world coordinate via [7](#eq-7). The error was computed as:

``` math
error = \left| \left| P_{world}- P_{reprojected} \right| \right|
\tag{8}
```

<p align="center" id="fig-17">
  <img src="docs/images/pnp%20evaluation.png" alt="performance of the PnP">
  <br><em>Figure 17: performance of the PnP</em>
</p>

## 8. Car Classification

The task of classify car images by their models was the most time consuming one. This was due to a variety of factors including, but not only, the choice of dataset, the complexity of the model and the available hardware resources in our possession.

### 8.1. Dataset selection

To pursuit the completion of this project two dataset have been taken into consideration:

- Stanford cars dataset ([5](#ref-5)) : this dataset consists of 16,185 images of 196 different car models, mostly prior to 2013[^5]
- DVM-car dataset ([6](#ref-6)) : this dataset consists of 1,451,784 images from 899 UK market car models, prior to 2020

Although the decision on which dataset to pick seems trivial, as DVM seems more suitable as more updated and with more available data-points, on a careful inspection it can be noted that DVM contains more outliers[^6], duplicates and reaches the astonishing 1.4M data-points by aggregating different years of production into the same model. The latter one is particularly bad for a classification problem (a Ford Focus from 2009 is completely different from a Ford focus produced in 2019) since it makes the dataset less clusterable, hence highly increasing the complexity of the problem to solve. Moreover, Stanford car dataset should be more affine for our classification task assuming images were taken directly from the road.\
We still end up choosing DVM over Stanford car dataset for the following reason:

1.  **Age of the dataset**: Stanford car dataset is too old for a real use case scenario. As stated early, a car from year 2012 is completely different from a car produced in year 2024, even if talking about the same model.
2.  **Partially resolved affinity problem with DVM**: in order to perform a successful classification the train data should be the most affine possible to the real word data that the model is going to make inference on. By using YOLO’s segmentation it was possible to fully extract the car that it’s going to be classified by the model (even the road background is removed). This partially helps in the effort of making the input passed to the model as similar as the train data on which it has been trained.
3.  **Performance evaluation**: several other projects ([7](#ref-7), [8](#ref-8)) reported an average of accuracy around 65-75% when doing classification task using Stanford car dataset. This in our opinion is a too weak result, taking into account that performance should decrease when applying the classification to a new environment such as the video stream.

### 8.2. Dateset cleanup

Given the above conditions, a good cleanup of the DVM-car dataset needed to be performed. We selected the first 20 most popular vehicles in the UK.[^7]

1.  Volkswagen Golf
2.  Ford Fiesta
3.  Toyota Yaris
4.  Vauxhall Corsa
5.  Volkswagen Polo
6.  Ford Focus
7.  Nissan Qashqai
8.  Audi A3
9.  Hyundai Tucson
10. Bmw 3 Series
11. Mercedes Benz A Class
12. Mini Clubman
13. Kia Sportage
14. Skoda Octavia
15. Volkswagen Tiguan
16. Ford Puma
17. Honda Civic
18. Opel Astra
19. Bmw 1 Series
20. Seat Leon

From this subset of car models only the classes where the cardinality of data-points were within 75% from the mean were selected. We obtain from such selection the following final 12 classes where the model has been trained:

1.  Volkswagen Golf
2.  Ford Fiesta
3.  Toyota Yaris
4.  Vauxhall Corsa
5.  Ford Focus
6.  Nissan Qashqai
7.  Audi A3
8.  Hyundai Tucson
9.  Mercedes Benz A Class
10. Kia Sportage
11. Volkswagen Tiguan
12. Bmw 1 Series

It’s important to note that every car model before 2015 has not been considered for the training of the CNN. This is important, as discussed early, to ensure a certain degree of clusterization of the dataset[^8]

<p align="center" id="fig-18">
  <img src="docs/images/class_selection.png" alt="Final classes used for training and the relative train, validation and test sizes">
  <br><em>Figure 18: Final classes used for training and the relative train, validation and test sizes</em>
</p>

This secondary selection based on the average of data-points has been made in order to obtain a balanced dataset, which helps a lot when evaluating metrics such as `loss` or `categorical accuracy` during training. Given the limited hardware resources, training and validation set have been further divided into two spit.

### 8.3. CNN selection & training

Once the dataset has been cleaned, the CNN structure was chosen. Given the limited availability of data (train cardinality after cleanup is ≈ 25k images) and previous results obtained by other (see [8](#ref-8), [7](#ref-7)) a custom CNN has been designed.

<p align="center" id="fig-19">
  <img src="docs/images/cnn_structure.png" alt="Structure of the convolutional neural network">
  <br><em>Figure 19: Structure of the convolutional neural network</em>
</p>

In figure [19](#fig-19) is possible to observe several convolutional layers (starting from 32 filters to 512, \*2 increase in filter count every convolutional layer) that aims to extract features from the images with a custom skip connection link to help gradient flow through training. Between the convolutional layers and the dense part of the NN a `GlobalAveragePooling` layer has been placed in order to enter the classification phase, while trying to avoid over-fitting. Thanks to this layer the neural network can accept different images size as input, even if the default one (300, 300, 3) is preferred. It’s also possible to note an augmentation layer `RandomBrigthness` at the top of the CNN, in order to augment data and make it more robust in case of light shifts. This is especially helpful when considering the domain in which the model needs to make inference.

<p align="center" id="fig-20">
  <img src="docs/images/loss_0.png" alt="Training and validation loss (1 of 2)">
  <img src="docs/images/loss1.png" alt="Training and validation loss (2 of 2)">
  <br><em>Figure 20: Training and validation loss</em>
</p>

In figure [20](#fig-20) it’s shown the trend of the train (in blue) and validation (in orange) loss. As we can see, the model generalizes well as the validation loss is generally below the train loss. Fluctuation in the validation loss are mainly due to a quite to large learning rate and also to the lack of training data. In fact, it’s notable that in the second graph, when the CNN sees the second batch of training data, that the fluctuation in the validation loss greatly reduces.

<p align="center" id="fig-21">
  <img src="docs/images/confusiion_matrix.png" alt="Confusion matrix and categorical accuracy (1 of 2)">
  <img src="docs/images/results.png" alt="Confusion matrix and categorical accuracy (2 of 2)">
  <br><em>Figure 21: Confusion matrix and categorical accuracy</em>
</p>

In figure [21](#fig-21) it’s instead possible to check the result of the training and the categorical accuracy on over 3000 images from the test set. Once again we can see that the model is sound and generalizes well on unseen data.

#### 8.3.1 Distinction with ’other’ models

In order to distinguish from this 12 classes the other cars, a custom handmade threshold filter has been applied. For each class a prediction confidence has been crafted by executing empirical test. In this manner, every time a frame containing a car is passed to the model that classify it in a certain class by giving a confidence score \[0,1\]. If the confidence score for such class is higher that the associated threshold, the frame is classified as the output of the model itself. Instead, in case the confidence is lower, the classification is overhauled and the prediction is set to `'other'` class.

### 8.4. Model final results

As previously mentioned, meanwhile the model performs greatly on the test set, it drops some accuracy with the video stream. This was an expected result, as the difference between DVM-car dataset and the input received from the segmentation of YOLO model (see figure [10](#fig-10)) are quite different. Moreover, noise introduced by camera and atmospheric condition challenges greatly the model.\
In general we are looking at 65-20-15[^9] split:

- **65% correct prediction** : the prediction is correct
- **20% omission**: the car is classified as other even if it belong in one of the 12 tracked classes. This is due to either a failure in classification model not able to recognize the car with consistency, or due to the bounding box being too small to be fed to the model itself[^10]
- **15% wrong prediction** : the prediction is wrong

Here below a couple of images are reported showing the classification model at work

<p align="center" id="fig-22">
  <img src="docs/images/classificator_output_0.png" alt="Classification model applied to a video stream. In green correct predictions, blue for omission and in red errors. (1 of 2)">
  <img src="docs/images/classificator_output_1.png" alt="Classification model applied to a video stream. In green correct predictions, blue for omission and in red errors. (2 of 2)">
  <br><em>Figure 22: Classification model applied to a video stream. In green correct predictions, blue for omission and in red errors.</em>
</p>

## 9. Structure from Motion

Last part of the project was to devise a method to obtain spatial information about the car without the use of the information provided by the dataset. We decided to use structure from motion which is a computer vision and photogrammetry technique that reconstructs 3D structures from a series of 2D images taken from different viewpoints. SfM simultaneously estimates camera parameters (position and orientation) and the three-dimensional structure of the scene by analyzing the motion of objects across multiple images. The core idea is to find the same features of the object in two images with different perspective. Once these corresponding features are identified, the next step involves calculating the relative positions of the cameras when each image was taken. This is done through a process known as camera pose estimation, where the rotation and translation of the camera are determined relative to a reference frame. After establishing the camera poses, the corresponding 2D features from different images are used to triangulate the 3D coordinates of points in the scene. This triangulation allows us to reconstruct the 3D structure of the object or environment being observed. As more images and corresponding features are added, the accuracy of the 3D reconstruction improves. Structure from motion is usually performed over a still object and a moving camera, but if we consider the system relative to a car, the sequence of frames of said car can be interpreted as different views of the same object, thus structure from motion is possible. We tried three different approaches:

- SIFT detector with Brute Force Matcher
- RootSIFT detector with FLAN based matcher
- Matching of the visible points of the 3D Bounding Box

Then triangulation was performed on all the 8 points of the 3D bounding box to obtain an estimate of the width,height and length of the car. Unfortunately the first two methods produced cubic boxes in whihc width, length and height were basically the same, whereas the third method produced results similar to the real dimensions. It needs to be said that the dimensions obtained by structure from motion are in camera coordinates and thus need to be converted in world coordinates by finding the scale factor s as the ratio of the width obtained in structure from motion, and the width obtained by the computation of the 3D world coordinates of the bottom edges of the bounding box via [7](#eq-7). Although the results were promising, we opted not to integrate this part in the complete pipeline as SfM to work needs two very clear images of the car in two different viewpoints. The extraction of said frames resulted cumbersome as it needs to take into consideration:

- Frame where car is not occluded
- Frame where the wheels are visible
- Frames need to be "far apart from each other", as subsequent frames might produce views of the car in the same position (e.g. car that stops before the crosswalk)

<p align="center" id="fig-23">
  <img src="docs/images/whl_sfm.png" width="50%" alt="Width, Lenght and Height obtaind in SfM and via IPM">
  <br><em>Figure 23: Width, Lenght and Height obtaind in SfM and via IPM</em>
</p>

<p align="center" id="fig-24">
  <img src="docs/images/results_sfm.png" width="50%" alt="Ration for dimensions via IPM and via SfM">
  <br><em>Figure 24: Ration for dimensions via IPM and via SfM</em>
</p>

## 10. Conclusions

In conclusion, the methods used provided fair and stable results that are in line with reality. We think the project aim has been successfully reached, but we there are further improvements that could be made.

- **Produce stable 3D bounding box and measurements:** a tracker can be implemented to keep track of the c values of the 3D bounding box so that c measurements do not depend on the tangency points found on the contour of the car (contour could be less than the real contour of the car due to occlusion). This could also be extended to keep track of the real measurements of the Car in the iteration so to remove outlier measurements
- **Automatic Camera Calibration:** implement an automatic camera calibration method such as [11](#ref-11) in order to make the pipeline fully automatic.
- **Integration of SfM:** finding a way to recognize good frames in order to produce a 3D estimation without the dataset.
- **Creation of a specific dataset for classification:** a creation of a label dataset taken directly from camera’s streams would greatly improve performance of the inference of the classificator when predicting car models on CCTV footage.

## 11. References

1.  <a id="ref-1"></a>*YOLOv8 documentation*, <https://docs.ultralytics.com>
2.  <a id="ref-2"></a>*YOLOv8 source code*, <https://github.com/ultralytics/ultralytics>
3.  <a id="ref-3"></a>*YOLOv8 models* , <https://docs.ultralytics.com/models/yolov8/>
4.  <a id="ref-4"></a>*Perspective-n-Point*, <https://en.wikipedia.org/wiki/Perspective-n-Point>
5.  <a id="ref-5"></a>*Stanford cars dataset*, <https://www.kaggle.com/datasets/jessicali9530/stanford-cars-dataset?select=cars_test>
6.  <a id="ref-6"></a>*DVM-car dataset*, <https://deepvisualmarketing.github.io/>
7.  <a id="ref-7"></a>*Car classification using Res-Net*, <https://www.statworx.com/en/content-hub/blog/car-model-classification-1-transfer-learning-with-resnet/>
8.  <a id="ref-8"></a>*Car classification task on Stanford car dataset* <https://medium.com/@albionkrasniqi22_80133/vehicle-classification-742403117f43>
9.  <a id="ref-9"></a>V. Kocur and M. Ftáčnik, "Detection of 3D bounding boxes of vehicles using perspective transformation for accurate speed measurement," Machine Vision and Applications, vol. 31, no. 7–8, 2020. doi: 10.1007/s00138-020-01117-x.
10. <a id="ref-10"></a>M. Rezaei, M. Azarmi, and F. M. Pour Mir, "Traffic-Net: 3D Traffic Monitoring Using a Single Camera," arXiv preprint arXiv:2109.09165, 2022. Available: <https://arxiv.org/abs/2109.09165>.
11. <a id="ref-11"></a>M. Dubská, A. Herout, R. Juránek, and J. Sochor, "Fully Automatic Roadside Camera Calibration for Traffic Surveillance," \*IEEE Transactions on Intelligent Transportation Systems\*, vol. 16, no. 3, pp. 1162-1171, 2015. doi: 10.1109/TITS.2014.2352854.

[^1]: It’s worth to be noted that this step requires some handcrafted features, in particular the vanishing point should be known.

[^2]: Perspective-n-Point requires camera calibration, described in section [4](#4-camera-calibration)

[^3]: Cross Stage Partial Networks with Focused Layers (C2f) layers are intended to improve the model’s ability to capture and retain important features while maintaining computational efficiency

[^4]: A contour of an object outlines the object’s shape by connecting its boundary points in the image. This is obtained by doing image segmentation

[^5]: mostly prior to 2013: this means that the models included in this dataset are at best from year 2012.

[^6]: An outlier is a data point that significantly different from others, potentially indicating variability or errors.

[^7]: We pick up UK most popular model because we choose utilize a video stream from the UK, but it’s also possible to select other subset to train the model

[^8]: In other words, we wanted to be sure that a certain model has recognizable features by the classification model, and by not considering models prior to 2015 we diminish the data sparsity of each class, hence forming a more clustered dataset.

[^9]: Accuracy take using empirical methods, not validated

[^10]: The bounding box could be up-scaled but be aware of the dimensionality problem: an image that has width and height of the 70% of a target image *x*, carries only 49% of the information in respect to image *x*.
