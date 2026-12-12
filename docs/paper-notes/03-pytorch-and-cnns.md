# 03 - PyTorch and CNNs: study notes

Project context: we classify ELPV electroluminescence (EL) solar cell images (grayscale, 300x300, 2,624 images, about 31% defective) as defective vs functional. We fine-tune an ImageNet-pretrained ResNet-18 in PyTorch, and we also run a few-shot prototype classifier on its features.

How to read these notes:
- Every number comes from the source named next to it, with a section, table or figure where the source has one.
- Lines marked **[Project note]** are our own engineering choices. They are not claims made by the source. Professors may ask where an idea came from, so keep the two apart.
- "Like you're 5" analogies are memory aids only. They are not technical definitions.

---

## 1. PyTorch "Learn the Basics" (official tutorial series)

- Link: https://docs.pytorch.org/tutorials/beginner/basics/intro.html
- Pages read: Intro, Tensors, Datasets & DataLoaders, Transforms, Build the Neural Network, Automatic Differentiation (autograd), Optimization Loop, Save & Load. (Quickstart is listed as page 0. It condenses the same material, so these notes do not cover it separately.)
- **ACCESS: full text** (all pages listed above)

### In one paragraph
This series walks through a complete PyTorch workflow using a small fully connected network that classifies FashionMNIST clothing images into 10 classes. Each page covers one step. **Tensors** are PyTorch's arrays and can live on a CPU or an accelerator. A **Dataset** returns one (image, label) pair, and a **DataLoader** groups those pairs into shuffled minibatches. **Transforms** turn raw images into float tensors. A model is a subclass of **nn.Module** with a `forward` method. **Autograd** records operations so that `loss.backward()` can compute gradients. The training loop repeats three steps (`zero_grad`, `backward`, `step`), and `model.train()`/`model.eval()` switch layers such as dropout and batch norm between training and evaluation behavior. Finally, you save the learned weights (`state_dict`) and load them back later.

### Key ideas

**1. Tensors carry shape, dtype and device.**
A tensor is a multi-dimensional array, similar to a NumPy array. Every tensor has a `shape`, a `dtype` (data type) and a `device` (where it is stored). Tensors are not moved to the GPU automatically. The page says "We need to explicitly move tensors to the accelerator using .to method (after checking for accelerator availability)." On the CPU, a tensor and a NumPy array can share memory, so changing one changes the other.
```python
t = torch.rand(3, 4)
print(t.shape, t.dtype, t.device)
if torch.accelerator.is_available():
    t = t.to(torch.accelerator.current_accelerator())
```
Like you're 5: A tensor is an egg carton. Its shape is how many rows and columns of cups it has, its dtype is what kind of egg goes in each cup, and its device is which kitchen the carton is sitting in.

**2. Tensor operations: indexing, joining, matrix multiply, in-place.**
Indexing and slicing work like NumPy (`t[:, 0]` is the first column). `torch.cat` joins tensors along a chosen dimension, and `@` (or `.matmul`) does matrix multiplication. Operations whose names end in `_` (such as `add_`) change the tensor in place. The page warns that in-place operations "save some memory, but can be problematic when computing derivatives", so their use is discouraged.
```python
first_col = t[:, 0]
joined = torch.cat([t, t, t], dim=1)
y = t @ t.T
t.add_(5)   # in-place: avoid during training
```
Like you're 5: Indexing is pointing at one cup in the carton. `cat` is taping cartons together. An in-place operation is scribbling on the original drawing instead of on a photocopy.

**3. Dataset: one sample at a time.**
A `Dataset` stores samples and their labels. A custom dataset needs three methods. `__init__` runs once when the object is created. `__len__` returns the number of samples. `__getitem__(idx)` loads one sample, applies any transforms, and returns `(image, label)`. The tutorial's example reads labels from a CSV file and images from a folder.
```python
class CustomImageDataset(Dataset):
    def __len__(self):
        return len(self.img_labels)
    def __getitem__(self, idx):
        image = decode_image(os.path.join(self.img_dir, self.img_labels.iloc[idx, 0]))
        label = self.img_labels.iloc[idx, 1]
        if self.transform: image = self.transform(image)
        return image, label
```
Like you're 5: The Dataset is a librarian. You say "book number 7" and the librarian hands you that one book and its sticker.

**4. DataLoader: minibatches and shuffling.**
A `DataLoader` wraps a Dataset and returns batches. The tutorial uses `batch_size=64` and `shuffle=True`. The reason, quoted from the page: "we typically want to pass samples in 'minibatches', reshuffle the data at every epoch to reduce model overfitting".
```python
train_dataloader = DataLoader(training_data, batch_size=64, shuffle=True)
X, y = next(iter(train_dataloader))   # X: a batch of 64 images, y: 64 labels
```
Like you're 5: The DataLoader is a lunch lady handing out trays of 64 cookies. She mixes up the cookie jar every day so you never get them in the same order.

**5. Transforms turn raw images into model-ready tensors.**
TorchVision datasets take a `transform` argument for the features and a `target_transform` argument for the labels. Both accept "callables containing the transformation logic." The current (v2) recipe uses `v2.ToImage()` followed by `v2.ToDtype(torch.float32, scale=True)`, which casts pixels to float32 and scales them to [0, 1]. The page says this pair replaces the legacy `ToTensor`. `v2.Lambda` wraps any custom function. The example uses it to one-hot encode labels.
```python
transform = v2.Compose([v2.ToImage(), v2.ToDtype(torch.float32, scale=True)])
target_transform = v2.Lambda(
    lambda y: F.one_hot(torch.tensor(y), num_classes=10).float())
```
Like you're 5: Transforms are washing and cutting vegetables before they go in the pot, so every piece is the same kind of clean and the same kind of size.

**6. Models are nn.Module subclasses with a forward method.**
You define layers in `__init__` and say how data flows through them in `forward`. The tutorial's network is `nn.Flatten` followed by `Linear(784, 512) -> ReLU -> Linear(512, 512) -> ReLU -> Linear(512, 10)`. The output is **logits**: raw scores in (-inf, inf). `nn.Softmax(dim=1)` turns logits into probabilities. You move the model with `.to(device)`. The page warns: "Do not call `model.forward()` directly!" Call `model(x)` instead.
```python
class NeuralNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.flatten = nn.Flatten()
        self.stack = nn.Sequential(nn.Linear(28*28, 512), nn.ReLU(), nn.Linear(512, 10))
    def forward(self, x):
        return self.stack(self.flatten(x))
model = NeuralNetwork().to(device)
```
Like you're 5: A model is a LEGO machine. `__init__` is the box of bricks, and `forward` is the instruction booklet that says which brick connects to which.

**7. Parameters are tracked automatically.**
Because the model subclasses `nn.Module`, PyTorch registers every weight and bias inside it. `model.parameters()` and `model.named_parameters()` list them. This is what you pass to the optimizer, and it is how you would freeze layers one by one.
```python
for name, param in model.named_parameters():
    print(name, param.size())
```
Like you're 5: It is like a class list. The teacher (the optimizer) can call every student's name without you writing the names down again.

**8. Autograd builds a graph and computes gradients.**
If a tensor has `requires_grad=True`, PyTorch records every operation on it in a directed acyclic graph (DAG). "In this DAG, leaves are the input tensors, roots are the output tensors." `loss.backward()` computes gradients and stores them in `.grad` on the leaf tensors. By default you can call `backward` only once per graph (unless you pass `retain_graph=True`). The graph is rebuilt on every forward pass.
```python
w = torch.randn(5, 3, requires_grad=True)
z = torch.matmul(x, w) + b
loss = torch.nn.functional.binary_cross_entropy_with_logits(z, y)
loss.backward()
print(w.grad)
```
Like you're 5: Autograd is a trail of breadcrumbs. When you are done walking, you follow the crumbs back home and note at each step how much it mattered.

**9. Gradients accumulate, so zero them each step.**
"the value of computed gradients is added to the `grad` property of all leaf nodes", so old gradients pile up unless you clear them. In a training loop, `optimizer.zero_grad()` does this.
```python
loss.backward()
optimizer.step()
optimizer.zero_grad()
```
Like you're 5: It is a tally board. If you don't wipe it before the next game, the old scores get added to the new ones.

**10. Turning off gradient tracking: no_grad, detach, frozen parameters.**
`torch.no_grad()` or `.detach()` stops gradient tracking. The page gives two reasons: "To mark some parameters in your neural network as frozen parameters" and "To speed up computations when you are only doing forward pass".
```python
with torch.no_grad():
    z = torch.matmul(x, w) + b      # z.requires_grad == False
z_det = z.detach()
```
Like you're 5: It is like turning off the security camera when you only want to look around, not record anything.

**11. The optimization loop.**
The tutorial's hyperparameters are `learning_rate = 1e-3`, `batch_size = 64` and `epochs = 5` (later set to 10 for the final run). The loss is `nn.CrossEntropyLoss`, which "combines nn.LogSoftmax and nn.NLLLoss". It takes raw logits, so you do not apply softmax before it. The optimizer is `torch.optim.SGD(model.parameters(), lr=learning_rate)`. Each batch does a forward pass, computes the loss, calls `backward()`, calls `step()`, and calls `zero_grad()`.
```python
model.train()
for X, y in dataloader:
    loss = loss_fn(model(X), y)
    loss.backward()
    optimizer.step()
    optimizer.zero_grad()
```
Like you're 5: You throw a ball at a target (forward), see how far you missed (loss), work out which way to adjust your arm (backward), adjust it (step), and then forget that throw before the next one (zero_grad).

**12. train() vs eval() mode, and evaluating under no_grad.**
`model.train()` and `model.eval()` are "important for batch normalization and dropout layers". In the tutorial's tiny network they are "unnecessary in this situation but added for best practices". In ResNet-18 they are not optional, because it has BatchNorm. The test loop runs inside `torch.no_grad()` so that "no gradients are computed during test mode", which also saves memory.
```python
model.eval()
with torch.no_grad():
    for X, y in test_loader:
        correct += (model(X).argmax(1) == y).type(torch.float).sum().item()
```
Like you're 5: Practice mode lets the coach change things. Game mode means you play exactly how you practiced.

**13. Save and load the state_dict.**
"PyTorch models store the learned parameters in an internal state dictionary, called `state_dict`." The best practice is to save only the `state_dict`, then load it into a freshly built model of the same architecture with `weights_only=True`. Call `model.eval()` before inference. The page warns: "Failing to do this will yield inconsistent inference results." Saving the whole model object relies on pickle and needs the class definition available at load time.
```python
torch.save(model.state_dict(), 'model_weights.pth')
model = build_model()   # same architecture
model.load_state_dict(torch.load('model_weights.pth', weights_only=True))
model.eval()
```
Like you're 5: The state_dict is your saved game file. To keep playing, you need the same game console (architecture) to load it into.

### Key numbers
- Tutorial hyperparameters: lr = 1e-3, batch size = 64, epochs = 5, later 10 (Optimization Loop page).
- FashionMNIST images are 28x28, so `nn.Flatten` produces 784 values. Hidden layers have 512 units, and the output has 10 classes (Build Model page).
- v2 transforms scale pixel values to [0, 1] (Transforms page).

### What we use from it in our project
- **Custom `Dataset` for ELPV.** `__getitem__` loads one 300x300 grayscale image, applies transforms, and returns `(image_tensor, label)` with label 0 = functional and 1 = defective.
  - **[Project note]** We turn the ELPV defect probability into a binary label. Notes 01/02 cover how we threshold it.
- **`DataLoader` with `shuffle=True` for training only.** Validation and test loaders are not shuffled.
- **Transforms.** We convert images to float tensors in [0, 1] before normalizing (see Source 2 for ImageNet normalization).
- **`nn.CrossEntropyLoss` on 2-class logits.** We do not put softmax inside the model.
- **The training loop.** We use `zero_grad`/`backward`/`step`, call `model.train()` for training epochs, and call `model.eval()` plus `torch.no_grad()` for validation, testing and feature extraction for the prototype classifier. ResNet-18 contains BatchNorm, so forgetting `eval()` would change its outputs.
- **`requires_grad = False` to freeze layers** in the linear-probe baseline.
- **Checkpoints.** We save the best `state_dict` and load it with `weights_only=True`.

### Likely interview questions
1. **Why do you call `optimizer.zero_grad()`?** Gradients accumulate by default ("the value of computed gradients is added to the grad property"). Without zeroing, each step would use the sum of old and new gradients.
2. **What is the difference between `model.eval()` and `torch.no_grad()`?** `eval()` changes how layers behave (BatchNorm uses its stored statistics, dropout turns off). `no_grad()` stops autograd from recording operations, which saves memory and time. For evaluation you want both.
3. **Why don't you apply softmax before `CrossEntropyLoss`?** `nn.CrossEntropyLoss` already "combines nn.LogSoftmax and nn.NLLLoss", so it expects raw logits.
4. **What do `__len__` and `__getitem__` do?** `__len__` returns the number of samples. `__getitem__(idx)` loads, transforms and returns one `(image, label)` pair. The DataLoader calls it to build batches.
5. **How do you save a model, and why that way?** We save `model.state_dict()` with `torch.save` and load it with `load_state_dict(torch.load(..., weights_only=True))`. The tutorial calls this best practice. Saving the whole model uses pickle and depends on the class definition being available at load time.

---

## 2. PyTorch "Transfer Learning for Computer Vision" tutorial

- Link: https://docs.pytorch.org/tutorials/beginner/transfer_learning_tutorial.html
- **ACCESS: full text**

### In one paragraph
The tutorial trains a classifier for ants vs bees, a small 2-class problem. It has "about 120 training images each for ants and bees" and "75 validation images for each class". It starts from an ImageNet-pretrained ResNet-18 and compares two scenarios. In **fine-tuning**, all weights start from the pretrained values and all of them keep training. In **fixed feature extractor** mode, all pretrained weights are frozen and only a new final fully connected layer is trained. In both cases the 1000-class `fc` layer is replaced with `nn.Linear(num_ftrs, 2)`. The training images use random-resized-crop and horizontal-flip augmentation, all images are normalized with ImageNet channel mean and std, and the training function keeps the weights from the epoch with the best validation accuracy.

### Key ideas

**1. Two scenarios: fine-tune vs fixed feature extractor.**
For fine-tuning, the tutorial says: "Instead of random initialization, we initialize the network with a pretrained network". For the fixed feature extractor: "we will freeze the weights for all of the network except that of the final fully connected layer". The motivation (quoting CS231n) is that "very few people train an entire Convolutional Network from scratch".
```python
model_ft = models.resnet18(weights='IMAGENET1K_V1')   # start from ImageNet weights
```
Like you're 5: Fine-tuning is hiring an experienced cook and letting them adjust every habit for your restaurant. A fixed feature extractor keeps the cook's knife skills exactly as they are and only teaches them your menu.

**2. Replace the final layer to match your number of classes.**
ResNet-18's last layer, `model.fc`, outputs 1000 ImageNet classes. You read its input size with `model.fc.in_features` and replace it with a new `nn.Linear` that has 2 outputs. The new layer is randomly initialized and trainable.
```python
num_ftrs = model_ft.fc.in_features
model_ft.fc = nn.Linear(num_ftrs, 2)
model_ft = model_ft.to(device)
```
Like you're 5: The old answer sheet had 1000 boxes to tick. We swap it for a sheet with just 2 boxes: "broken" or "OK".

**3. Freezing: requires_grad = False plus optimizing only the head.**
For the fixed feature extractor, every pretrained parameter gets `requires_grad = False`. The new `fc` layer is created afterwards, and new layers have `requires_grad=True` by default. Only `model_conv.fc.parameters()` is passed to the optimizer.
```python
model_conv = torchvision.models.resnet18(weights='IMAGENET1K_V1')
for param in model_conv.parameters():
    param.requires_grad = False
model_conv.fc = nn.Linear(num_ftrs, 2)
optimizer_conv = optim.SGD(model_conv.fc.parameters(), lr=0.001, momentum=0.9)
```
Like you're 5: You glue every piece of the toy down except the last one, then you only wiggle that last piece.

**4. ImageNet preprocessing and augmentation.**
Training images go through `RandomResizedCrop(224)`, `RandomHorizontalFlip()`, `ToTensor()` and `Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])`. Validation images go through `Resize(256)`, `CenterCrop(224)`, `ToTensor()` and the same `Normalize`. Validation has no random augmentation, so evaluation is repeatable.
```python
train_tf = transforms.Compose([transforms.RandomResizedCrop(224), transforms.RandomHorizontalFlip(),
    transforms.ToTensor(), transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
val_tf = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224),
    transforms.ToTensor(), transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
```
Like you're 5: The pretrained network learned to see in a certain light. Normalizing sets the lights in our room the same way so it sees properly. Random flips and crops are like showing a kid the same toy from different sides.

**5. Train/val phases with set_grad_enabled.**
`train_model` loops over epochs. Each epoch has a `train` phase (with `model.train()`) and a `val` phase (with `model.eval()`). Inside each phase, `torch.set_grad_enabled(phase == 'train')` turns gradient tracking on only during training.
```python
for phase in ['train', 'val']:
    model.train() if phase == 'train' else model.eval()
    for inputs, labels in dataloaders[phase]:
        with torch.set_grad_enabled(phase == 'train'):
            loss = criterion(model(inputs), labels)
            if phase == 'train': optimizer.zero_grad(); loss.backward(); optimizer.step()
```
Like you're 5: In practice you write in pencil and fix mistakes. In the quiz you just answer.

**6. Learning-rate schedule (StepLR).**
Both scenarios use `optim.SGD(lr=0.001, momentum=0.9)` with `lr_scheduler.StepLR(step_size=7, gamma=0.1)`, which multiplies the learning rate by 0.1 every 7 epochs. `scheduler.step()` is called once per training phase. `train_model` defaults to `num_epochs=25`.
```python
optimizer_ft = optim.SGD(model_ft.parameters(), lr=0.001, momentum=0.9)
exp_lr_scheduler = lr_scheduler.StepLR(optimizer_ft, step_size=7, gamma=0.1)
```
Like you're 5: At first you take big steps toward the cookie jar. When you get close, you take tiny steps so you don't knock it over.

**7. Keep the best checkpoint by validation accuracy.**
When validation accuracy improves, the function saves the model weights. At the end it loads the best weights back. So the final model is the best validation epoch, not the last epoch.
```python
if phase == 'val' and epoch_acc > best_acc:
    best_acc = epoch_acc
    torch.save(model.state_dict(), best_model_params_path)
model.load_state_dict(torch.load(best_model_params_path, weights_only=True))
```
Like you're 5: You keep the best drawing you made all week, not just the last one.

**8. Why the frozen version is faster.**
The page says: "On CPU this will take about half the time compared to previous scenario. This is expected as gradients don't need to be computed for most of the network. However, forward does need to be computed."
```python
# only fc has requires_grad=True -> backward stops at fc
sum(p.numel() for p in model_conv.parameters() if p.requires_grad)
```
Like you're 5: Grading only the last page of a test is quicker than grading every page, but you still have to flip through the whole test to reach it.

### Key numbers (all from the tutorial page)
- Data: about 120 training images per class and 75 validation images per class (ants/bees).
- Input size 224x224. Validation images are resized to 256, then center-cropped to 224.
- Normalize mean = [0.485, 0.456, 0.406], std = [0.229, 0.224, 0.225].
- Optimizer: SGD, lr = 0.001, momentum = 0.9. StepLR step_size = 7, gamma = 0.1. Default num_epochs = 25. Batch size 4.
- One rendered run of the page reported best val accuracy 0.934641 for fine-tuning and 0.954248 for the fixed feature extractor. These come from a single run on a tiny validation set and are not a general result.
- Timing: the page says fine-tuning "should take around 15-25 min on CPU. On GPU though, it takes less than a minute". It also says the fixed extractor takes "about half the time" on CPU.

### What we use from it in our project
- **Pretrained weights.** We load `models.resnet18(weights='IMAGENET1K_V1')`.
- **New 2-class head.** We replace `model.fc` with `nn.Linear(model.fc.in_features, 2)` (functional vs defective).
- **ImageNet normalization.** We use mean [0.485, 0.456, 0.406] and std [0.229, 0.224, 0.225], because the pretrained filters expect inputs on that scale.
- **[Project note] Grayscale input.** The tutorial uses RGB images and does not cover 1-channel input. ResNet-18's first conv expects 3 input channels. We copy the single grayscale channel into all 3 channels, for example with `transforms.Grayscale(num_output_channels=3)` or `x.repeat(3, 1, 1)`, and then apply the 3-channel ImageNet normalization. This keeps the pretrained conv1 weights usable without any change to the architecture. Another option is to replace conv1 with a 1-channel conv, but that throws away or requires adapting pretrained weights, so we did not choose it.
- **[Project note] Resolution.** ELPV images are 300x300. We resize or crop to 224x224 to match the tutorial's ImageNet recipe. ResNet ends in global average pooling, so other sizes also run (see CS231n on parameter sharing). 224 is simply the size the network was pretrained on.
- **Freezing vs fine-tuning.** The fixed-feature-extractor setup is our linear-probe baseline. Full fine-tuning is our main model. The tutorial's pattern of `requires_grad=False` plus passing only the trainable parameters to the optimizer is exactly how we freeze.
- **Validation-based checkpointing.** We keep the best epoch by validation metric.
  - **[Project note]** We use a validation metric suited to class imbalance (about 31% defective), such as F1 or balanced accuracy, rather than plain accuracy. The tutorial uses accuracy.
- **Augmentation.** We keep the training/validation split in augmentation, with random transforms only on the training set.
  - **[Project note]** We think about which augmentations are physically sensible for EL cell images, such as flips.
- **Prototype classifier features.** We run the backbone with `fc` removed (or replaced by `nn.Identity()`) under `eval()` + `no_grad()` to get 512-d embeddings. The 512 is `model.fc.in_features` for ResNet-18. Check it in code with `print(model.fc.in_features)`.

### Likely interview questions
1. **What's the difference between fine-tuning and feature extraction?** Fine-tuning starts from pretrained weights and updates all of them. Feature extraction freezes every pretrained weight and trains only the new final layer. The tutorial does both on the same ResNet-18.
2. **Why those mean/std numbers?** They are the ImageNet channel statistics the tutorial uses with its pretrained ResNet-18. Using the same normalization gives the pretrained filters inputs on the scale they were trained on.
3. **How do you freeze layers in PyTorch?** Set `param.requires_grad = False` on those parameters and give the optimizer only the trainable ones (in the tutorial, `model_conv.fc.parameters()`).
4. **Why is feature extraction faster?** "gradients don't need to be computed for most of the network. However, forward does need to be computed."
5. **Your images are grayscale. How does a 3-channel ImageNet model accept them?** This is our design choice, not something the tutorial covers. We copy the gray channel 3 times so conv1's pretrained weights still apply, then normalize as usual.

---

## 3. Stanford CS231n notes (ConvNets, Transfer Learning, NN training)

- Links:
  - https://cs231n.github.io/convolutional-networks/
  - https://cs231n.github.io/transfer-learning/
  - https://cs231n.github.io/neural-networks-2/ (data preprocessing, initialization, batch norm, regularization, loss functions)
  - https://cs231n.github.io/neural-networks-3/ (sanity checks, babysitting learning, updates, learning-rate annealing, hyperparameter search)
- **ACCESS: full text** (all four pages)

### In one paragraph
The convolutional networks page explains why fully connected networks don't scale to images and how conv layers fix that with local connectivity and parameter sharing. It also covers how output sizes are computed, what pooling does, common layer patterns and famous architectures (including ResNet, the ILSVRC 2015 winner). The transfer learning page describes using a pretrained ConvNet as a fixed feature extractor or fine-tuning it, and gives a four-case rule of thumb based on how big your dataset is and how similar it is to ImageNet. The two training pages cover preprocessing (compute statistics on training data only), initialization, batch norm, regularization, loss functions, sanity checks (expected initial loss, overfitting a tiny subset), reading loss and accuracy curves, optimizers, learning-rate decay and random hyperparameter search.

### Key ideas

**1. Why ConvNets instead of fully connected nets for images.**
"Regular Neural Nets don't scale well to full images." A single fully connected neuron on a 200x200x3 image would need 200*200*3 = 120,000 weights, and "this full connectivity is wasteful". ConvNets arrange neurons in 3D volumes (width, height, depth), and each layer transforms one 3D volume into another.
Like you're 5: To find a lost toy in a big room, you don't stare at the whole room at once. You look at one small patch at a time with a flashlight.

**2. Conv layer: local connectivity, receptive field, parameter sharing.**
Each neuron connects only to a small spatial region (its receptive field) but to the full input depth. A 5x5 filter on a 3-channel input has 5*5*3 = 75 weights plus a bias. Neurons in the same depth slice share one set of weights, so the same filter slides across the whole image. In the AlexNet example, sharing means the first conv layer has 96*11*11*3 = 34,848 weights + 96 biases = 34,944 parameters. Without sharing it would need 105,705,600.
Like you're 5: It is one rubber stamp used all over the page, instead of carving a new stamp for every spot.

**3. Output size formula.**
Output width = (W - F + 2P)/S + 1, where W is the input size, F the filter size, P the zero-padding and S the stride. The result must be an integer. AlexNet example: input 227, F=11, S=4, P=0 gives (227-11)/4+1 = 55, so a 55x55x96 output (290,400 neurons, each with 11*11*3 = 363 weights + 1 bias = 364 parameters).
Like you're 5: If you slide a 3-block ruler along a 5-block shelf, counting how many places it fits tells you how wide the answer row is.

**4. Pooling and 1x1 convolutions.**
Pooling downsamples each channel and has no parameters. The common setting is 2x2 with stride 2, which "discards 75% of the activations". Max pooling sends the gradient back only to the max input. A 1x1 convolution makes sense because filters span the full input depth, so it computes a dot product across channels.
Like you're 5: Pooling is shrinking a photo by keeping the brightest dot in each little square.

**5. Layer patterns and small filters.**
The common pattern is `INPUT -> [[CONV -> RELU]*N -> POOL?]*M -> [FC -> RELU]*K -> FC`. The notes advise "Prefer a stack of small filter CONV to one large receptive field CONV layer". Three stacked 3x3 layers see a 7x7 region using 27C^2 parameters, compared with 49C^2 for one 7x7 layer, and they add more non-linearities. ResNet is listed as the ILSVRC 2015 winner with "special skip connections and a heavy use of batch normalization". The notes also say it drops the stack of fully connected layers at the end. Per He et al., it ends with global average pooling plus a single fc classifier.
Like you're 5: Three small steps get you as far as one giant leap, but they are easier to control.

**6. Memory is the main bottleneck.**
For VGGNet, the notes estimate "TOTAL memory: 24M * 4 bytes ~= 93MB / image (only forward!)" and 138M parameters, with 102,760,448 of them in the first FC layer. The notes say "the largest bottleneck to be aware of when constructing ConvNet architectures is the memory bottleneck", and suggest reducing the batch size if a network does not fit.
Like you're 5: If your backpack is too full, carry fewer books per trip.

**7. Transfer learning: three scenarios.**
(a) **ConvNet as fixed feature extractor**: remove the last FC layer and train a linear classifier (such as a linear SVM or softmax) on the rest of the network's features. For AlexNet these are 4096-D "CNN codes". (b) **Fine-tuning**: also continue backpropagation into the pretrained weights, either all layers or only the higher layers. "the earlier features of a ConvNet contain more generic features (e.g. edge detectors or color blob detectors)" and later layers become more specific to the original classes. (c) **Pretrained models**: people release checkpoints for others to start from.
Like you're 5: A kid who already knows shapes and colors learns "apple vs orange" much faster than a baby.

**8. The four-case rule of thumb.**
- Small and similar: don't fine-tune, because of overfitting risk. Train a linear classifier on the CNN codes.
- Large and similar: fine-tune the whole network.
- Small and very different: train a linear classifier, but on activations from earlier in the network, because the top layers are more dataset-specific.
- Large and very different: you can train from scratch, but pretrained initialization is often still beneficial. Fine-tune everything.
Practical advice: use a **smaller learning rate** for the pretrained weights than for the new classifier, because "we expect that the ConvNet weights are relatively good" and don't want to distort them too quickly. Thanks to parameter sharing, pretrained nets can run on images of a different spatial size.
Like you're 5: If you only have a few new picture cards, don't relearn everything. Just learn the new names. If you have tons of cards, you can practice more deeply.

**9. Data preprocessing: zero-center, normalize, train-only statistics.**
Subtract the mean and optionally divide by the std. PCA and whitening are "not used with Convolutional Networks". The key pitfall, verbatim: "any preprocessing statistics (e.g. the data mean) must only be computed on the training data, and then applied to the validation / test data." Computing the mean over the whole dataset before splitting "would be a mistake".
Like you're 5: You can't peek at the test answers to decide how to study.

**10. Initialization, batch norm and regularization.**
Don't initialize all weights to zero, because then every neuron gets the same gradient. For ReLU networks, He initialization (`w = np.random.randn(n) * sqrt(2.0/n)`) "is the current recommendation". Batch normalization forces activations toward a unit Gaussian and "networks that use Batch Normalization are significantly more robust to bad initialization". It is placed after FC/conv layers and before non-linearities. Regularization options are L2 (weight decay), dropout (p = 0.5 is "a reasonable default") and inverted dropout, which is preferred.
Like you're 5: Batch norm is a referee who keeps every player's energy level about the same, so nobody runs wild or falls asleep.

**11. Loss functions.**
For classification the notes give the SVM hinge loss and softmax cross-entropy, L_i = -log(e^{f_{y_i}} / sum_j e^{f_j}). For independent yes/no attributes they recommend a binary classifier per attribute (logistic loss). For regression, L2 loss is "much harder to optimize than a more stable loss such as Softmax", and the notes suggest putting outputs into bins when possible.
Like you're 5: Cross-entropy gives you a big "ouch" when you were very sure and very wrong, and only a small "ouch" when you were almost right.

**12. Sanity checks and babysitting training.**
Before training, check that the initial loss matches chance. With softmax over 10 classes it should be -ln(0.1) = 2.302. Also check that you can overfit about 20 examples to zero loss with regularization off. If that fails, "it is not worth proceeding to the full dataset". During training, watch the loss curve. A learning rate that is too high gets "stuck at worse values of loss". A big gap between train and val accuracy means overfitting. A weight-update/weight-magnitude ratio of "around 1e-3" is a rough healthy target.
Like you're 5: Before a long road trip, check that the car starts and turns. Don't wait until you are on the highway.

**13. Optimizers, learning-rate decay and hyperparameter search.**
Momentum is typically about 0.9 (values like 0.5, 0.9, 0.95 and 0.99 are cross-validated), and Nesterov momentum "consistenly [sic] works slightly better". Adam's recommended settings are eps=1e-8, beta1=0.9, beta2=0.999, and Adam is "currently recommended as the default algorithm to use". Step decay (for example, halve every 5 epochs or multiply by 0.1 every 20 epochs) is "slightly preferable" because it is easy to interpret. Search the learning rate on a log scale (`10 ** uniform(-6, 1)`), prefer random search over grid search, use one decent validation set, and go from coarse to fine.
Like you're 5: To find the best spot on a dartboard, throw darts all over first, then throw more around the spot that scored best.

### Key numbers (with page references)
- 200x200x3 input means 120,000 weights per fully connected neuron (ConvNets page, Architecture Overview).
- AlexNet conv1: 227 to 55x55x96, 290,400 neurons, 364 parameters per neuron. 34,944 parameters with sharing vs 105,705,600 without (ConvNets page, Conv layer).
- 2x2 stride-2 pooling discards 75% of activations (ConvNets page, Pooling).
- Three 3x3 layers use 27C^2 parameters vs 49C^2 for one 7x7 layer (ConvNets page, Layer patterns).
- VGGNet: about 93MB per image forward memory, 138M parameters (ConvNets page, Computational considerations).
- AlexNet CNN codes are 4096-D (Transfer Learning page).
- Initial softmax loss for 10 classes is 2.302. Overfit about 20 examples. Weight:update ratio about 1e-3 (NN-3, sanity checks and babysitting).
- Momentum about 0.9. Adam eps 1e-8, beta1 0.9, beta2 0.999 (NN-3, parameter updates).
- He initialization uses std sqrt(2/n). Dropout default p = 0.5 (NN-2).

### What we use from it in our project
- **Where our problem sits on the four-case chart.**
  - **[Project note]** ELPV is small (2,624 images) and fairly different from ImageNet (grayscale EL images of solar cells, not natural photos). CS231n suggests a linear classifier, possibly on earlier-layer features, for small and very different data. Fine-tuning carries overfitting risk.
  - So we compare a frozen linear probe against full fine-tuning instead of assuming one is better.
  - We use a smaller learning rate for the pretrained backbone than for the new head, as CS231n advises.
- **Normalization statistics from training data only.**
  - We use the fixed ImageNet mean/std, which do not depend on our data, so there is no leakage there.
  - **[Project note]** If we ever compute our own ELPV statistics, they come from the training split only.
- **Sanity check of the initial loss.**
  - **[Project note]** For 2 classes, the analogue of CS231n's 10-class check is -ln(0.5) ≈ 0.693 for uniform predictions. That number is our arithmetic, not the source's.
  - We also check that the model can overfit a tiny subset.
- **Reading the curves.** We plot train and val loss/metric and treat a growing gap as overfitting. Our responses are augmentation, weight decay, early stopping and freezing more layers.
- **Optimizer and schedule.** We use SGD with momentum 0.9 or Adam with default betas, plus step decay. We search the learning rate on a log scale.
- **Prototype classifier.** It is a "ConvNet as fixed feature extractor" use. The features are ResNet-18's penultimate 512-d output (the counterpart of AlexNet's 4096-D CNN codes).

### Likely interview questions
1. **Why use convolutions instead of a fully connected network on 300x300 images?** Full connectivity is "wasteful": the notes' example has 120,000 weights per neuron for 200x200x3. Conv layers use local receptive fields and share weights across positions, so they need far fewer parameters.
2. **Your dataset is small and unlike ImageNet. What does CS231n suggest?** In the small, very different case, train a linear classifier, possibly on earlier-layer activations, because fine-tuning risks overfitting. That is why we test a frozen probe as well as fine-tuning.
3. **Why use a smaller learning rate for pretrained layers?** The pretrained weights are "relatively good", so we don't want to distort them "too quickly and too much".
4. **What is a common preprocessing mistake?** Computing statistics such as the mean over the whole dataset before splitting. Statistics "must only be computed on the training data".
5. **How do you know training is working before the full run?** Check that the initial loss matches chance, and check that you can overfit a tiny subset (about 20 examples) to near-zero loss.

---

## 4. He et al., "Deep Residual Learning for Image Recognition" (ResNet)

- Citation: Kaiming He, Xiangyu Zhang, Shaoqing Ren, Jian Sun. "Deep Residual Learning for Image Recognition." arXiv:1512.03385 (v1, 10 Dec 2015); CVPR 2016. https://arxiv.org/abs/1512.03385
- **ACCESS: full text** (arXiv PDF v1)

### In one paragraph
Deeper networks should, in principle, be at least as good as shallower ones. In practice, plain networks that are made deeper get *higher training error*, not just higher test error. The authors call this the **degradation problem** and say it "is not caused by overfitting". Their fix is to make a few stacked layers learn a **residual** F(x) = H(x) - x and add the input back through an identity **shortcut connection**, so each block outputs F(x) + x. Identity shortcuts add no parameters and no meaningful computation. With them, the authors train networks up to 152 layers on ImageNet. A 34-layer ResNet beats its 18-layer version, and an ensemble reaches 3.57% top-5 test error, which won 1st place in the ILSVRC 2015 classification task. ResNet-18, the model we use, is the smallest ImageNet variant in Table 1.

### Key ideas

**1. The degradation problem.**
As plain networks get deeper, "accuracy gets saturated ... and then degrades rapidly. Unexpectedly, such degradation is not caused by overfitting, and adding more layers to a suitably deep model leads to higher training error" (Sec. 1, Fig. 1: 20-layer vs 56-layer plain nets on CIFAR-10). It is a training (optimization) difficulty, because a deeper model could in theory copy the shallow model and add identity layers.
Like you're 5: Stacking more blocks should make a taller tower. Instead, the tall tower wobbles more, even though you could have just added blocks that do nothing.

**2. Residual learning: F(x) + x.**
Instead of making stacked layers fit the desired mapping H(x) directly, the authors let them fit F(x) := H(x) - x, so the block outputs F(x) + x (Sec. 3.1). The hypothesis: "if an identity mapping were optimal, it would be easier to push the residual to zero than to fit an identity mapping by a stack of nonlinear layers" (Sec. 1). Fig. 7 shows that the learned residual responses are generally small, which supports this idea.
Like you're 5: Instead of redrawing the whole picture, you only draw the changes on tracing paper on top of the original.

**3. Shortcut connections: identity vs projection.**
The building block is Eq. (1): y = F(x, {W_i}) + x. "Identity shortcut connections add neither extra parameter nor computational complexity" (Sec. 1). When the dimensions change, Eq. (2) uses a projection, y = F(x, {W_i}) + W_s x, implemented with 1x1 convolutions. Options compared (Sec. 3.3, Table 3): (A) zero-padding identity, (B) projection only when dimensions increase, (C) all projections. B is slightly better than A and C is marginally better than B, but "projection shortcuts are not essential for addressing the degradation problem".
Like you're 5: The shortcut is a slide next to the stairs. You can always slide straight down to the next floor, so nothing gets lost on the way.

**4. Architecture design (plain baseline and ResNet).**
The design follows VGG with mostly 3x3 filters. If the feature map size stays the same, the number of filters stays the same. If the map is halved, the number of filters doubles. Downsampling is done by stride-2 convolutions. The network ends with "a global average pooling layer and a 1000-way fully-connected layer with softmax" (Sec. 3.3).
Like you're 5: Every time the picture gets smaller, you use twice as many kinds of detectors to look at it.

**5. ResNet-18 specifically (Table 1).**
- conv1: 7x7, 64 filters, stride 2, giving 112x112 output, followed by 3x3 max pool, stride 2.
- Four stages (conv2_x to conv5_x), each with 2 basic blocks of two 3x3 convs: 64 channels at 56x56, 128 at 28x28, 256 at 14x14, 512 at 7x7.
- Then average pool, 1000-d fc and softmax.
- FLOPs: 1.8x10^9.
- Downsampling happens in conv3_1, conv4_1 and conv5_1 with stride 2.
Like you're 5: ResNet-18 is a building with 4 floors and 2 rooms per floor. On each floor up, the windows get smaller but there are more of them.

**6. Bottleneck blocks for deeper nets.**
For ResNet-50/101/152, each block is 1x1, 3x3, 1x1 convolutions. "the 1x1 layers are responsible for reducing and then increasing (restoring) dimensions, leaving the 3x3 layer a bottleneck with smaller input/output dimensions" (Sec. 4.1, Fig. 5). Identity shortcuts matter especially here, because a projection shortcut would double time complexity and model size. ResNet-18/34 use the simpler two-3x3 "basic" block instead.
Like you're 5: Squeeze the toothpaste tube thin in the middle so it is cheaper to push through, then let it widen again.

**7. ImageNet training recipe (Sec. 3.4).**
- Augmentation: the shorter side is resized randomly in [256, 480] for scale augmentation, then a 224x224 crop is taken (from the image or its horizontal flip), with the per-pixel mean subtracted and standard color augmentation.
- Batch norm "right after each convolution and before activation".
- Optimization: SGD with mini-batch 256, learning rate starting at 0.1 and "divided by 10 when the error plateaus", up to 60x10^4 iterations, weight decay 0.0001, momentum 0.9, and no dropout.
- Testing: 10-crop testing for comparisons.
Like you're 5: It is the recipe card for how the network went to school.

**8. Results: depth now helps.**
- Table 2 (top-1 error, 10-crop, ImageNet val): plain-18 27.94 vs ResNet-18 27.88, and plain-34 28.54 vs ResNet-34 25.03.
- With residual learning, the 34-layer net is better than the 18-layer one, which reverses the plain-net result.
- For 18 layers the accuracies are similar, but "the 18-layer ResNet converges faster" (Sec. 4.1, Fig. 4).
Like you're 5: With the slide added, the taller tower finally beats the short one, and even the short tower gets built faster.

### Key numbers (exact, with references)
- Depth up to 152 layers, "8x deeper than VGG nets" yet lower complexity (Abstract).
- Ensemble: 3.57% top-5 error on the ImageNet test set, 1st place in ILSVRC 2015 classification (Abstract; Table 5).
- 28% relative improvement on COCO object detection (Abstract).
- FLOPs: ResNet-18 1.8x10^9, ResNet-34 3.6x10^9, ResNet-50 3.8x10^9, ResNet-101 7.6x10^9, ResNet-152 11.3x10^9 (Table 1). VGG-19 is 19.6 billion and VGG-16 15.3 billion (Sec. 3.3, Sec. 4.1).
- 34-layer plain/ResNet uses 3.6 billion FLOPs, "only 18% of VGG-19" (Sec. 3.3).
- Table 2, top-1 val error (10-crop): plain-18 27.94, ResNet-18 27.88, plain-34 28.54, ResNet-34 25.03. ResNet-34 reduces top-1 error by 3.5% vs plain-34 (Sec. 4.1).
- Table 3, 10-crop val (top-1 / top-5): ResNet-34 A 25.03/7.76, B 24.52/7.46, C 24.19/7.40, ResNet-50 22.85/6.71, ResNet-101 21.75/6.05, ResNet-152 21.43/5.71.
- Best single model: ResNet-152 with 4.49% top-5 val error (Table 4; Sec. 4.1).
- ImageNet 2012: 1000 classes, 1.28 million training images, 50k validation, 100k test (Sec. 4.1).
- Training recipe: batch 256, lr 0.1 divided by 10 on plateau, up to 60x10^4 iterations, weight decay 0.0001, momentum 0.9 (Sec. 3.4).
- CIFAR-10: a 110-layer ResNet reaches 6.43% error. A 1202-layer net (19.4M parameters) gets 7.93%, which the authors attribute to overfitting (Sec. 4.2, Table 6).

### What we use from it in our project
- **Backbone choice.** ResNet-18 is the smallest ImageNet ResNet in Table 1 (1.8x10^9 FLOPs). That fits a 2,624-image dataset and modest compute better than deeper variants. **[Project note]** This is our reasoning. The paper does not discuss small datasets.
- **Architecture facts.** It uses a 3-channel 224x224 input, conv1 7x7/64/stride 2, four stages of two basic blocks (64, 128, 256, 512 channels) and global average pooling before the fc layer. The fc layer takes 512 features, which is why our new head is `nn.Linear(512, 2)` and our prototype embeddings are 512-d. (512 is the conv5_x channel count in Table 1, and global average pooling turns each channel into one number.)
- **Batch norm everywhere** ("right after each convolution and before activation"). This is why `model.train()` vs `model.eval()` matters for us, and why very small fine-tuning batches can make BN statistics noisy.
  - **[Project note]** That second point is general practice, not a claim from this paper.
- **Global average pooling.** The pooled 512-d vector is a natural image embedding for the prototype classifier.
- **Paper recipe vs ours.** The paper trains from scratch with lr 0.1. We fine-tune from pretrained weights, so we use a much smaller learning rate (the tutorial uses 0.001), in line with CS231n's advice.

### Likely interview questions
1. **What problem do residual connections solve?** The degradation problem: deeper plain nets get higher *training* error, which is "not caused by overfitting" (Sec. 1, Fig. 1). Residual blocks make it easy to represent an identity mapping, so extra depth does not hurt optimization.
2. **What exactly does a residual block compute?** y = F(x, {W_i}) + x (Eq. 1). The stacked layers learn the residual F, and the identity shortcut adds x back. When dimensions change, a projection W_s x (1x1 conv) is used instead (Eq. 2).
3. **Do shortcuts add parameters?** Identity shortcuts add "neither extra parameter nor computational complexity". Only projection shortcuts (options B/C) add parameters.
4. **Describe ResNet-18.** From Table 1: 7x7/64 stride-2 conv, 3x3 max pool, then 4 stages of 2 basic blocks each (3x3 convs at 64, 128, 256, 512 channels), then global average pooling and an fc layer, about 1.8x10^9 FLOPs. That is 1 + 16 + 1 = 18 weighted layers.
5. **Is ResNet-18 better than a plain 18-layer net?** In accuracy they are about the same (27.88 vs 27.94 top-1 error, Table 2), but ResNet-18 "converges faster". The big gains from residual learning show up at 34 layers and deeper.

---

## 5. Yosinski et al., "How transferable are features in deep neural networks?"

- Citation: Jason Yosinski, Jeff Clune, Yoshua Bengio, Hod Lipson. "How transferable are features in deep neural networks?" NIPS 2014. arXiv:1411.1792. https://arxiv.org/abs/1411.1792
- **ACCESS: full text** (arXiv PDF v1, including supplementary material)

### In one paragraph
Networks trained on natural images learn Gabor-like and color-blob filters in their first layer, which look *general*. The last layer must be *specific* to its classes. The paper measures where along the network that change from general to specific happens. The authors split ImageNet's 1000 classes into two 500-class halves (A and B). They train a network on each half, copy the first n layers from one network into a new network, and retrain the rest on B, with the copied layers either frozen or fine-tuned. They find that transfer is hurt by two separate effects: **specificity** of higher-layer features, and **fragile co-adaptation** between neighboring layers that are split apart. Transfer gets worse as the tasks become less similar, but transferred features still beat random ones. Surprisingly, transferring and then fine-tuning gives *better* generalization than training on the target directly.

### Key ideas

**1. General vs specific features.**
First-layer features (Gabor filters, color blobs) appear "regardless of the exact cost function and natural image dataset", so the authors call them general. Last-layer features are specific (Sec. 1). They define generality operationally: how well features learned on task A work for task B (Sec. 2).
Like you're 5: Knowing what lines and colors are helps with any picture book. Knowing "this is a tabby cat" only helps with cat books.

**2. The experimental design (AnB, BnB and the + versions).**
baseA and baseB are 8-layer networks trained on their 500-class halves. **BnB** (selffer) copies the first n layers from baseB and freezes them, then trains the upper layers on B. **AnB** (transfer) copies the first n layers from baseA and freezes them, then trains on B. **BnB+** and **AnB+** are the same, except all layers keep learning (fine-tuned) (Sec. 2, Fig. 1). BnB is the control that separates co-adaptation effects from specificity effects.
Like you're 5: To test whether a borrowed bike part fits, you also test putting back the *same* bike's own part. If even that wobbles, the problem is taking the bike apart, not the part.

**3. Fragile co-adaptation (an optimization effect).**
For BnB, layers 1-2 are fine, but "layers 3, 4, 5, and 6, particularly 4 and 5, exhibit worse performance" (Sec. 4.1, point 2). This is evidence of "fragile co-adapted features on successive layers" that the upper layers cannot relearn alone. By layers 6-7, performance is nearly back to the base level. The authors note that such optimization difficulty may be "worse in the middle of a network than near the bottom or top".
Like you're 5: Two kids who practiced a dance together can't easily finish it with a new partner, even if the new partner is just as good.

**4. Specificity in the higher layers.**
For AnB, "Layers one and two transfer almost perfectly", layer 3 drops slightly, and "layers 4-7 show a more significant drop" (Sec. 4.1, point 4). "On layers 3, 4, and 5, the first effect [lost co-adaptation] dominates, whereas on layers 6 and 7 ... the specificity of representation dominates".
Like you're 5: The top floors of the building were decorated for someone else's party, so they don't fit your party.

**5. Fine-tuning fixes it, and transfer + fine-tune generalizes better.**
BnB+ performs about as well as the base, so fine-tuning recovers what co-adaptation lost (Sec. 4.1, point 3). AnB+ "generalize[s] better than those trained directly on the target dataset", even after 450k fine-tuning iterations (Sec. 4.1, point 5). This is not explained by longer training, because BnB+ trains for just as long without the boost.
Like you're 5: A kid who learned piano first and then learns guitar ends up a slightly better guitarist than a kid who only ever played guitar.

**6. Task distance matters (man-made vs natural split).**
With a deliberately dissimilar split (551 man-made classes vs 449 natural classes), frozen transfer degrades more: "a drop by the final layer for similar tasks of only 8% vs. 25% for dissimilar tasks" (Sec. 4.2-4.3, Fig. 3 bottom).
Like you're 5: Skills from riding a bike help more with riding a scooter than with swimming.

**7. Transferred features beat random filters.**
Using random, untrained weights for the first n layers, "Performance falls off quickly in layers 1 and 2, and then drops to near-chance levels for layers 3+" (Sec. 4.3). "transferring even from a distant task is better than using random filters". The authors note this differs from the earlier small-network, small-dataset result of Jarrett et al. (2009), and that the comparison is not straightforward.
Like you're 5: A hand-me-down coat from your cousin, even if it is for the wrong season, is better than a coat sewn from random scraps.

**8. When to freeze vs fine-tune (from the introduction).**
"If the target dataset is small and the number of parameters is large, fine-tuning may result in overfitting, so the features are often left frozen." If the target dataset is large or the number of parameters is small, fine-tuning can improve performance (Sec. 1).
Like you're 5: If you only have a few practice pages, don't rewrite your whole notebook. Just add a few notes at the end.

### Key numbers (exact, with references)
- ImageNet (ILSVRC2012): 1,281,167 training images, 50,000 test images, 1000 classes (Sec. 2, footnote 1).
- Each 500-class half has about 645,000 examples (Sec. 2).
- Dissimilar split: 551 man-made vs 449 natural classes (Sec. 2).
- 8-layer network (Caffe reference implementation of the Krizhevsky et al. architecture). n ranges over {1,...,7} (Sec. 2-3).
- baseB (500 classes): top-1 accuracy 0.625, i.e. 37.5% error, vs 42.5% top-1 error for the 1000-class network (Sec. 4.1, point 1; Supp. A).
- AnB+ average boost over baseB: 1.6% across layers 1-7, 1.8% for layers 3-7, 2.1% for layers 5-7. Over the selffer BnB+ control: 1.4%, 1.4% and 1.7% (Table 1; Sec. 4.1, point 5).
- Frozen transfer drop by the final layer: 8% for similar tasks vs 25% for dissimilar tasks (Sec. 4.3, Fig. 3 bottom).
- Training: SGD, batch 256, momentum 0.9, weight decay 0.0005, lr 0.01 divided by 10 every 100,000 iterations, 450,000 iterations, about 9.5 days per network on an NVidia K20 (Supp. A).

### What we use from it in our project
- **Justification for starting from ImageNet weights.** Even transfer from a distant task "is better than using random filters", and transfer + fine-tune can boost generalization.
  - **[Project note]** EL solar cell images are far from ImageNet, so we expect *lower* layers (edges, blobs) to transfer best and the top layers to be the most ImageNet-specific.
  - The paper's experiments are within ImageNet. Applying them to EL images is our extrapolation.
- **Freeze vs fine-tune is an empirical question for us.** Our target set is small (2,624 images). The paper's intro suggests freezing when data is small and parameters are many. Its AnB+ result suggests fine-tuning can still help. So we report both a frozen probe and full fine-tuning.
- **Where to cut.** The co-adaptation finding warns that freezing only *part* of the network and splitting in the middle can hurt unless the upper part is fine-tuned. That is one reason to prefer either a fully frozen backbone (only the head trains) or full fine-tuning over arbitrary partial freezing.
  - **[Project note]** The paper used an AlexNet-style network, not a ResNet. Treat this as a caution, not a proven result for ResNet-18.
- **Prototype classifier.** Prototypes built from frozen penultimate features rely on those features being reasonably general. The paper's evidence that later layers become task-specific is a known limitation we should mention when discussing results.

### Likely interview questions
1. **What did Yosinski et al. measure, and how?** How general or specific each layer's features are. They split ImageNet into two 500-class tasks, copied the first n layers from a network trained on A into a network trained on B, and compared the result with controls (Sec. 2, Fig. 1).
2. **What two things hurt transfer?** (1) Higher-layer features specializing to the original task. (2) Optimization difficulty from splitting fragile co-adapted layers, which is worst around layers 3-5 (Abstract; Sec. 4.1).
3. **Does fine-tuning help even if you have plenty of data?** In their experiments, yes. AnB+ beat baseB by 1.6% on average across layers 1-7 (2.1% when keeping at least 5 layers), and the boost was not due to longer training (Sec. 4.1, Table 1).
4. **What happens when tasks are dissimilar?** Transfer degrades more. By the final layer, frozen features drop 25% for the man-made/natural split vs 8% for random splits. Transferred features still beat random weights (Sec. 4.2-4.3, Fig. 3).
5. **How does this inform freezing ResNet-18 on ELPV?** Low-level features should transfer well. High-level ones are more ImageNet-specific. Partial freezing in the middle can hurt without fine-tuning. Our small dataset argues for freezing, but AnB+ shows fine-tuning can still help, so we test both. (The application to ELPV is our reasoning, not the paper's.)

---

## Quick cross-source cheat sheet
- **ImageNet normalization:** mean [0.485, 0.456, 0.406], std [0.229, 0.224, 0.225] (PyTorch transfer tutorial).
- **New head:** `model.fc = nn.Linear(model.fc.in_features, 2)` (PyTorch transfer tutorial). For ResNet-18 the input size is 512 (conv5_x channels, He et al. Table 1).
- **Freeze:** `p.requires_grad = False` and pass only the trainable parameters to the optimizer (PyTorch transfer tutorial; autograd page).
- **Evaluate:** `model.eval()` + `torch.no_grad()` (Optimization Loop page). This matters because ResNet uses BN after every conv (He et al. Sec. 3.4).
- **Fine-tune learning rate:** smaller than from-scratch training. The tutorial uses 0.001; He et al. trained from scratch with 0.1. CS231n says to use a smaller rate for pretrained weights.
- **Grayscale to 3 channels:** a [Project note], not taken from any of these sources.
