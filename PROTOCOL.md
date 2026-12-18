# Three views of a new object · revised protocol

This revision follows the first evaluation. The question and primary comparison are unchanged. A data audit motivated a new split. The tests with rotated cameras are exploratory because they were designed after seeing the first results on ModelNet10. The same 908 test IDs are used again, so this revision is not an independent confirmation on another dataset.

## Question and prediction

For the same classifier and the same budget of three images, does spacing the cameras 120° apart improve category recognition over three neighboring cameras 30° apart? The working hypothesis is that wider coverage exposes more complementary geometry. One plausible exception is a rectangular object with a distinctive front. A nearby oblique view might preserve that detail better than two views of the back.

## Data and representation

Use [Princeton ModelNet10](https://modelnet.cs.princeton.edu/download.html), a collection of orientation-aligned CAD models in ten categories. The input is rendered imagery and the target is the object category. Preserve all 908 official test objects. Group inputs before splitting or training. Treat a pixel below 255 as foreground. Compare the twelve full-resolution masks under all cyclic camera shifts and their reflections. A reflection reverses both the order of the views and the columns in each image. For each alignment, divide the total number of foreground pixels in the intersections by the total in the unions.

Link pairs with a maximum intersection over union (IoU) of at least 0.99. This permits at most one disagreement per hundred pixels in the combined foreground. Merge linked pairs transitively, then exclude every official training ID in a repeated group, including those shared only within training. This conservative screen can remove distinct objects with similar outlines and can miss other near duplicates. No training member shares a retained group with validation or test.

The grouping uses test geometry solely to prevent overlaps. No test labels, errors or classifier scores enter the group key. Split the remaining official training objects within class, with 10% rounded to the nearest object for validation and seed 460. All views of an object stay together.

Center each bounding box, scale by the farthest vertex from its center, and render at 30° elevation. The first camera faces the object from the negative y direction. Azimuth advances by 30°. Orthographic projection, triangle depth testing, two-sided shading and 2× supersampling produce grayscale images at 224 × 224. The encoder sees three copies of the grayscale channel with ImageNet normalization.

## Training

Freeze [ResNet-18](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html) with ImageNet-1K V1 weights in evaluation mode. Each view gives 512 features. A single view and pooled features use the same classifier architecture, a fixed layer normalization followed by a trainable linear layer. The attention variant also learns one score per view. No model sees the angle index. Train a separate head per method, view count and random seed using [experiment.json](experiment.json). Each epoch draws a uniform subset without replacement per object. Within a seed, matched runs use the same starting classifier, object order and sampling stream.

Use validation accuracy for checkpoint selection, with the first epoch winning ties. For three views, average correctness over all 220 unordered triples. At other budgets use all distinct equally spaced groups. Fit no classifier or hyperparameter on the test split.

**Numerical reproducibility.** An initial v2 pass on the new split used default cuDNN convolution settings. All 50 saved classes agreed on CPU, but the largest top-score difference was 0.00203 in probability. That failed the 0.0001 replay tolerance. With TF32 convolution disabled, the same checkpoint check reduced this to about 0.000005. Regenerate both feature grids and retrain all settings in FP32. Use this repeat throughout, irrespective of whether its accuracy increases or decreases.

## Evaluation

1. **Primary comparison.** For the same three-view max-pooled model, compare the four distinct equally spaced triples with the twelve adjacent triples including wraparound. Within each condition every angle is represented equally. Compute correctness for each triple separately. Average within each object and then across the three seeds. The effect is the mean paired difference in percentage points. For 5,000 bootstrap draws, sample whole silhouette groups with replacement. Each sampled group contributes all its objects and their paired results. Divide by the number of sampled objects in that draw. Report the 2.5th and 97.5th percentiles. Repeat with equal weight per distinct group as a sensitivity check. These intervals condition on the fitted models.
2. **Angle selection.** Report the exact average over all 220 triples as a random-view reference. Select one fixed triple only by the highest mean validation accuracy over seeds. Resolve a tie by the first combination in ascending index order. Compare this choice with the rotation-averaged policies on the test split. An advantage at one fixed orientation may reflect the dataset alignment.
3. **View count.** Compare 1, 2, 3, 4, 6 and 12 evenly spaced views with max pooling. Heads are trained separately at their own budgets. Count once per prediction, without averaging logits over starts.
4. **Fusion and impaired input.** Compare max, mean and learned attention for the same three evenly spaced views. Rotate a Gaussian blur (37 × 37, σ = 6 pixels) over one of the three inputs. Also remove one view without retraining. Compare attention scores on the same view before and after blur. A high score alone cannot establish a causal explanation.

Report accuracy and macro-F1. For each seed and policy, form one confusion matrix over its object and camera-group pairs, then compute macro-F1. Each object has the same number of groups within a policy. Do not treat these pairs as independent objects. For fixed examples use seed 17 and the explicitly stated angle indices. No test-time selection of the best angle for an individual object.

## Why the split changed

The v1 filter hashed the images in a fixed order. It removed 141 training IDs but missed `table_0194` and `table_0397`. Moving the first six images of one object to the end gives twelve pixel-identical views of the other object. Allowing rotations with exact grayscale matching would exclude 148 training IDs. Matching exact foreground masks under rotation would exclude 306.

Before retraining, a geometry check found that the 12 masks of `monitor_0517` and `monitor_0264` differ at just one pixel. The same holds for `toilet_0358` and `toilet_0177`. This invalidated the proposed exact-mask rule. Testing thresholds on masks alone, including reflection, would remove 414 training IDs at 99.9%, 444 at 99.5% and 460 at 99%. The last threshold is the conservative choice for this study. Freeze it before fitting v2. Keep the full official test split in every comparison.

## Additional checks motivated by v1

1. **Keep spacing fixed, rotate the rig.** For the selected triple, report accuracy at its validation-selected orientation and then average over all twelve 30° rotations of the same layout. Compare that rotation average with the corresponding average for adjacent and uniform layouts. Use the same three-view max heads in every case.
2. **Render halfway between the training angles.** Render new views at 15°, 45°, …, 345° for all 908 test objects. Keep elevation, lighting, preprocessing, seeds and checkpoints unchanged. Do not interpolate the old images. Repeat the uniform-minus-adjacent comparison and calculate the paired change in that difference relative to the original angles. These are new views of the same objects.
3. **Examine the four-view dip.** Keep each four-view max head fixed. Report all six distinct square rotations in 15° increments from 0° through 75°. Retain the initial comparison of 495 quartets and the alternative offsets (0°, 60°, 120°, 240°) on the original grid. Do not use test results to select a new deployment layout.

## Background

- CS460 lectures on cameras, filters, CNNs, attention and 3D deep learning. Lecture 13, slides 6–11, motivated the pooling experiment.
- Wu et al. (2015), [3D ShapeNets](https://3dshapenets.cs.princeton.edu/). The original creators retain rights to the CAD models. Use the official source for research.
- Su et al. (2015), [Multi-View Convolutional Neural Networks for 3D Shape Recognition](https://openaccess.thecvf.com/content_iccv_2015/papers/Su_Multi-View_Convolutional_Neural_ICCV_2015_paper.pdf). This implementation pools final view descriptors and does not reproduce their complete network or benchmark.
- He et al. (2016), [Deep Residual Learning for Image Recognition](https://openaccess.thecvf.com/content_cvpr_2016/html/He_Deep_Residual_Learning_CVPR_2016_paper.html). The encoder comes from torchvision.
