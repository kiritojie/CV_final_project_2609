# Three views of a new object

## Question and prediction

For the same classifier and the same budget of three images, does spacing the cameras 120° apart improve category recognition over three neighboring cameras 30° apart? The working hypothesis is that wider coverage exposes more complementary geometry. One plausible exception is a rectangular object with a distinctive front. A nearby oblique view might preserve that detail better than two views of the back.

## Data and representation

Use [Princeton ModelNet10](https://modelnet.cs.princeton.edu/download.html), a collection of orientation-aligned CAD models in ten categories. The input is rendered imagery and the target is the object category. Preserve all 908 official test objects. Hash the 12 ordered pixel arrays of each object. Exclude training entries in exact duplicate groups, including conflicting labels. Split the remaining official training objects by class, with 10% rounded to the nearest object for validation and seed 460. No views of an object cross splits.

Center each bounding box, scale by the farthest vertex from its center, and render at 30° elevation. The first camera faces the object from the negative y direction. Azimuth advances by 30°. Orthographic projection, triangle depth testing, two-sided shading and 2× supersampling produce grayscale images at 224 × 224. The encoder sees three copies of the grayscale channel with ImageNet normalization.

## Training

Freeze [ResNet-18](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html) with ImageNet-1K V1 weights in evaluation mode. Each view gives 512 features. A single view and pooled features use the same classifier architecture, a fixed layer normalization followed by a trainable linear layer. The attention variant also learns one score per view. No model sees the angle index. Train a separate head per method, view count and random seed using [experiment.json](experiment.json). Each epoch draws a uniform subset without replacement per object. Within a seed, matched runs use the same starting classifier, object order and sampling stream.

Use validation accuracy for checkpoint selection, with the first epoch winning ties. For three views, average correctness over all 220 unordered triples. At other budgets use all distinct equally spaced groups. Fit no classifier or hyperparameter on the test split.

## Evaluation

1. **Primary comparison.** For the same three-view max-pooled model, compare the four distinct equally spaced triples with the twelve adjacent triples including wraparound. Within each condition every angle is represented equally. Compute correctness for each triple separately. Average within each object and then across the three seeds. The effect is the mean paired difference in percentage points. Resample objects, retaining all their predictions, for a 95% percentile bootstrap interval. This interval describes object sampling variability given the fitted models.
2. **Angle selection.** Report the exact average over all 220 triples as a random-view reference. Select one fixed triple only by the highest mean validation accuracy over seeds. Resolve a tie by the first combination in ascending index order. Compare this choice with the rotation-averaged policies on the test split. An advantage at one fixed orientation may reflect the dataset alignment.
3. **View count.** Compare 1, 2, 3, 4, 6 and 12 evenly spaced views with max pooling. Heads are trained separately at their own budgets. Count once per prediction, without averaging logits over starts.
4. **Fusion and impaired input.** Compare max, mean and learned attention for the same three evenly spaced views. Rotate a Gaussian blur (37 × 37, σ = 6 pixels) over one of the three inputs. Also remove one view without retraining. Compare attention scores on the same view before and after blur. A high score alone cannot establish a causal explanation.

Report accuracy and macro-F1. For each seed and policy, form one confusion matrix over its object and camera-group pairs, then compute macro-F1. Each object has the same number of groups within a policy. Do not treat these pairs as independent objects. For fixed examples use seed 17 and the explicitly stated angle indices. No test-time selection of the best angle for an individual object.

**Data audit before test evaluation.** The rendering pass found 903 distinct ordered view stacks among 908 test IDs. Keep the official test split for the main result and repeat the paired comparison with one vote per distinct stack as a sensitivity check. Of the 141 excluded training IDs, 54 matched a test rendering and 87 belonged to repeated groups inside the training split. The resulting training and validation sizes are 3,465 and 385.

## Background

- CS460 lectures on cameras, filters, CNNs, attention and 3D deep learning. Lecture 13, slides 6–11, motivated the pooling experiment.
- Wu et al. (2015), [3D ShapeNets](https://3dshapenets.cs.princeton.edu/). The original creators retain rights to the CAD models. Use the official source for research.
- Su et al. (2015), [Multi-View Convolutional Neural Networks for 3D Shape Recognition](https://openaccess.thecvf.com/content_iccv_2015/papers/Su_Multi-View_Convolutional_Neural_ICCV_2015_paper.pdf). This implementation pools final view descriptors and does not reproduce their complete network or benchmark.
- He et al. (2016), [Deep Residual Learning for Image Recognition](https://openaccess.thecvf.com/content_cvpr_2016/html/He_Deep_Residual_Learning_CVPR_2016_paper.html). The encoder comes from torchvision.
