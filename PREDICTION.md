# Prediction
Written on 26 Dec 2026, before seeing any tuning or final results.

1. Distillation should improve test accuracy over hard labels, because the teachers' scores show which classes look similar.
2. CLIP should help more than ResNet-18. It is more accurate (87.9% vs 80.5% validation), and ResNet-18 already gets 100% on the student training images, so its scores may add less beyond the labels.
3. The dilated CNN should perform about the same as the control or slightly worse, because CIFAR-10 images are small and dilation may miss fine detail.
4. Distillation should help both CNNs by a similar amount.

We had already seen the 2-epoch smoke tests and the teacher accuracies.
