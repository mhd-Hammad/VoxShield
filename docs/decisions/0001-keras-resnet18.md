# 0001 ResNet18 in Keras, no Audio Spectrogram Transformer

**Status:** accepted

**Context.** The training data is small (13,949 clips), the domain gap to ImageNet is large, and the course requires Keras. Grad-CAM must work on the model. The Audio Spectrogram Transformer (AST) is a strong alternative but is published for PyTorch only.

**Decision.** Use the ImageNet-pretrained ResNet18 from KerasHub (`resnet_18_imagenet`). Copy each 1-channel log-mel spectrogram into 3 channels. Fine-tune layer3 and layer4 at a low learning rate (AdamW 1e-4) with dropout and early stopping. ResNet50 was rejected because the main risk was shortcut learning, not a lack of capacity.

**Consequences.** Training fits free T4 GPUs. Grad-CAM works directly on layer3. The model is limited to 2 s windows, and longer context needs a separate clip-level step (see 0008).
