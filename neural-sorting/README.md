## Neural Sorting
This project explores the concept of sorting using neural networks.


### Learning
The model is trained under supervised training.


### Dataset
The dataset consists of a list of list of numbers, generated randomly.


### Model Architecture
The assumption I made is that this is a non-linear problem, my reason is that if it was a linear problem, it will exist a general universal permutation matrix that can sort any list of numbers with a fixed length (this hipotetical permutation matrix will be the weights matrix), but this is false. 
So I expect that this is a non linear problem.

A theoretical way to attack this problem is to use a dropout layer to create a non linear model, dropout with `0.5` factor enables a upper bound of `2^n` sub networks, enough to create `2^n` different permutation matrices [0], where `n` is the length of the list of numbers. The model will learn to select the optimal permutation matrix that sorts the list of numbers. 

[0] [Dropout: A Simple Way to Prevent Neural Networks from Overfitting](https://jmlr.org/papers/v15/srivastava14a.html)


### Loss function
The loss function compute the total entropy of a list of numbers. The entropy is calculated using the formula:

`loss(x) = sum(|x_i - x_(i-1)|)`

The loss is numerically verified in the notebook.

In which order sorting can be done, is still under discussion, i think in how is loss computed, if the loss is computed from left to right the model will learn to sort in ascending order, if the loss is computed from right to left the model will learn to sort in descending order.


### Optimizer
Classic SGD is used.


### Training
The whole training process consist in minimizing the `loss function` (entropy) of the given list of numbers, the model will learn the optimal configuration of that list where disorder is minimized, so the numbers will be sorted in ascending or descending order depending on the `minimum` value of the loss function.


### Tech stack
[TinyTorch](https://github.com/cecinuga/tiny-torch) is used (thorcino on pypi), my custom deep learning framework, build on top of Numpy.