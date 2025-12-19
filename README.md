# Deep Convolutional Generative Adversatial Network (DCGAN) Demonstration
This project's executable files are the .ipynb files to make use of pyplot to visualize results. When testing, Jupyter Lab was used to run the .ipynb files.

"Data_Train.ipynb" in its current state shows the output produced when running "training.py" while setting the value of the variable "dataset_name" to "celeba".
- This trained an image generator network to produce fake images for the CelebA dataset.
- The network weights are saved in "celeba_gen.pth".
- Note: To recreate this behavior yourself, you must manually open "training.py" and set "dataset_name" to "celeba".

"Small_Data_Train.ipynb" in its current state shows the output produced when running "training.py" while setting the value of the variable "dataset_name" to "cifar10".
- This trained an image generator network to produce fake images for the CIFAR-10 dataset.
- The network weights are saved in "cifar10_gen.pth".
- Note: To recreate this behavior yourself, you must manually open "training.py" and set "dataset_name" to "cifar10".

"Data_Classify.ipynb" in its current state shows the output produced when running "Binary_Classifier.py" while passing the parameter "augment=False" into the custom function "get_combined_dataloader()".
- This trains a binary classifier to separate the CelebA and CIFAR-10 datasets.
- Note: To recreate this behavior yourself, you must manually open "Binary_Classifier.py" and set the parameter "augment" to "False" when running the function "get_combined_dataloader()".

"Data_Classify_Augment.ipynb" in its current state shows the output produced when running "Binary_Classifier.py" while passing the parameter "augment=True" into the custom function "get_combined_dataloader()".
- This trains a binary classifier to separate the CelebA and CIFAR-10 datasets after augmenting each dataset using their respective generators.
- Note: To recreate this behavior yourself, you must manually open "Binary_Classifier.py" and set the parameter "augment" to "True" when running the function "get_combined_dataloader()".