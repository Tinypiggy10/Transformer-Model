# Transformer Model
__Minimum Requirements__
_Hardware_:
CPU: Any multi-core processor from the last 10+ years
RAM: 4-8GB system RAM (depending on dataset size)
Storage: 5GB free space

_Software_:
VS Code
Python 3.8+
Dependencies

__Recommended Specifications__
_Hardware_:
CPU: High-end multi-core processor (Intel Core i7/i9 or AMD Ryzen 7/9)
RAM: 16-32GB system RAM
GPU: NVIDIA RTX 4070/4080 or better with 12+ GB VRAM
Storage: 50GB+ SSD space, additional storage for large datasets
Display: 1440p or 4K for better GUI experience

_Software_:
Python 3.9-3.10 (optimal compatibility)
Latest PyTorch with CUDA 11.8 or 12.x
NVIDIA drivers 530+ for recent CUDA support



### User Manual
__Installation__
Ensure Python 3.8+ is installed
Clone the Git Repository
Open the folder your chosen code editor
Run `pip install --trusted host pypi.org --trustedhost pypi.python.org --trusted host files.pythonhosted.org -r requirements.txt` in terminal to install the necessary libraries
__IMPORTANT__: To run a file, you can choose to either click Run in your IDE, or run ‘python3 filename.py’ in a terminal. Henceforth, all instructions will just state ‘run filename.py’.

__Manage Datasets__
It is recommended to have a minimum of 500mb of data to train a BPE tokeniser, and a recommended minimum of 150mb to train a model. It is strongly recommended that the data used for training demonstrates turn taking between speakers. The datasets must also be in the .csv format. An example dataset has been provided to demonstrate the correct formatting. The datasets can also optionally include the emotion signpost tokens; for each token

__Process Datasets__
If the speaker turns are not marked in accordance with the speaker tokens (e.g. 'person 1:, user:', etc), these can be substituted using the file dataset_preprocess.py.
To do this:
Run dataset_preprocess.py
Input the speaker token to be replaced
Input the replacing speaker token. The default tokens used are <speaker1> and <speaker2> for the two respective roles.
Repeat for the other speaker role.
Enter an empty line to exit the program.

__Create a Tokeniser__
A Tokeniser file is needed before a model can be generated. If this is your first time using the system or just want to create a new tokeniser for any reason:
Run gen_vocab.py
For each dataset in the dataset folder:
Enter the percentage portion of the dataset (in decimal form) you want to use to generate the tokenizer. Note that these do not need to be turn-based conversations
Enter the columns that contain the data that you want to use. This helps avoid using common metadata as conventional data, such as data item ID number
Once the process is complete and you are prompted to, enter a save name for the tokenizer. This program will then save the tokenizer to the folder ‘tokenizers’ in the main folder, creating the folder if it’s not already there.

__Train a Model__
To train a model, it is recommended to have a minimum of 150mb of data in the datasets folder that exhibits turn taking using the correct speaker tokens.
Run train.py
Select whether you are choosing to load a model or generate a new model.
If loading a preexisting model, input the name of the model.
Similar to the process of creating a tokenizer, for each dataset in the ‘datasets’ folder:
Enter the percentage portion of the dataset you’d like to use (in decimal form) in the training process.
Enter the columns of the dataset that contain the data you’d like to use.
Specify the tokeniser being used. Note that Models have a many-to-one relationship with tokenizers: many models can use the same tokenizer, but each individual model cannot use multiple tokenizers. If a tokeniser is found, it will be used. However, if a tokeniser is not found, a new one will be created, as according to the section ‘Create a Tokenizer’ above.
Specify how many epochs(sets) of training to run.
Once the training is complete, enter the model name you’d like to save to.
During training, you have several features for safety and fluidity:
Inputting ‘BREAK’ will stop training prematurely, allowing you to save a model before the training is complete.
Inputting ‘PAUSE’ will pause the training, and the associated timers.
The program will also autosave every 5 minutes to retain changes made in the event of an unexpected crash or fatal error, ensuring that training progress is saved.

Note: Implemented is a quickload intended to reduce the intermediary time between training loops. Returning an empty value at various points results in various outputs.
When selecting between loading and generating a new model, returning an empty value selects to load a model.
When specifying the name of the model, an empty prompt defaults to ‘main_model’. Similarly, when saving the model, the default name is ‘main_model’.
When specifying the tokenizer, the default value is ‘bpe_tokenizer’.
When specifying percentage of a dataset to be used for training, it will default to 0%
When specifying percentage of a dataset to be used for tokenizer generation, it will default to 100%
Using this quickstart, if a preexisting model and tokeniser with the correct names are present, a training loop only needs input for the useful columns of each dataset.

__Chatbot GUI__
_Prerequisites and Initialising_
To use the primary features of the chatbot GUI, a model and tokenizer must be present in a folder named ‘equipped’ in the main directory.
If the GUI is run without this folder existing, it will create the folder. Otherwise, you can create the folder yourself. Inside the folder named’ ‘equipped’ must be a model and a corresponding tokenizer, named ‘model’ and ‘bpe_tokenizer’ respectively. 
If the folder named ‘equipped’ does not exist, run Tkinter_GUI.py to generate it. Alternatively, create this folder manually.
Move an existing model (likely from the ‘models’ folder) or a copy of it into the folder labeled ‘equipped’.
Ensure the model is named ‘model.pt’
Move the corresponding tokenizer or a copy of the tokenizer into ‘equipped’.
Ensure the tokenizer is named ‘bpe_tokenizer.json’
Run Tkinter_GUI.py

_Chat Management_
Note that you are able to manage your chats without having a complete ‘equipped’ folder, though you will not be able to view the contents of any chats.

_After running Tkinter_GUI.py, to create a chat_:
Click the ‘New Chat’ button
Enter the name of the chat
Click ‘OK’ to confirm



_To rename a chat_:
On the listing of the chat you would like to rename, click on the rename button
Enter the new name of the chat
Click ‘OK’ to confirm changes



_To delete a chat_:
On the listing of the chat you would like
to delete, click on the delete button


Included is also a refresh button, so non-updated changes such as manual file additions or removals can be shown.


_Chat Usage_
To open a chat, click anywhere on the listing of the chat, excluding the two buttons explained above. 



To send a message, type into the textbox and either click on the send button, or press the ‘return’ key. Since the return key is utilised, to enter a new line, press Shift+Return.



__Advanced Configuration__
_Model Size_
The listed are the default model size parameters and their corresponding variables throughout the codebase:
Vocabulary Size (vocab_size) - 20257
Model Depth (d_model) - 256
Max Length (max_len) - 1024
Number of Attention Heads (num_heads) - 8
Number of Transformer Blocks/Layers (num_layers) - 8
This is independent for each file that uses it. If you would like to generate and train a model with a different size, you will need to change the model size parameters in main.py. These can be found at the beginning of the main function.
If you would like to use a model with a different size, you will need to change the model size parameters in Tkinter_GUI.py. These can be found within the call to the Transformer class at the beginning of the function ‘initiate_model’.
_NOTES_:
It isn’t possible to load a model in the training function or GUI if it is not the same size. As it is difficult to tell the size of a model simply from it’s save file, it is recommended to not change these parameters, and if you do change them, keep record the size of different models using a text document or similar for future reference.
The depth of the model (d_model) must be divisible by the number of attention heads (num_heads) in order for the QKV to function. This is asserted in the code, so ensure that this is true to prevent the error from occurring.

_Model Parameters_
General model generation parameters, primarily being the temperature(temp), dropout rate (dropout), top-K (k) and max output length (max_output), can influence the output of the model. The dropout rate can be found and altered in the file transformer.py. Note that the variable is referenced multiple times: It is only necessary to alter the variable at the highest level, so during the initialisation of the Transformer class. The other three parameters can all be found in the file generate.py, specifically when defining the ‘generate_text’ function.
NOTE:
Like with the model size, changing the max output size will make it incompatible with other models, and you will not be able to load a model if this parameter is incorrect.
_Batch Size_
Altering Batch Size is a balance between available resources and training speed. The larger the batch size, if the hardware permits, the faster the training process as more data is processed in parallel, but the more memory the process uses. If the training process is crashing for seemingly no reason with no terminal message, the process may be getting killed by the system for using too much memory. This can be resolved by lowering the batch size. Below is a table of recommended batch sizes based on available hardware.
_Hardware_
_Recommended Range_
Standard CPU (Intel/AMD)
1 - 4
Apple Silicon (M1/M2) CPU
2 - 8
Apple Silicon GPU (MPS Backend)
4 - 16
Entry-Level GPU (e.g., NVIDIA GTX, 4-8GB VRAM)
8 - 32
High-End GPU (e.g., NVIDIA RTX 3080+, 12+GB VRAM)
32 - 128


The batch size can be changed in the file train.py, specifically in the call to the ‘DataLoader’ class in the main function.   

__Troubleshooting__
If the program is crashing for seemingly no reason without leaving an error message of any sort, it may be that the program is using too much memory and is being terminated by the system.
To test if this is the case, if on MacOS, open the Console and click on ‘Start streaming’, before beginning the program again.
Once the program crashes, click ‘Stop’ to stop recording messages, and search for messages using keywords like ‘python’ or ‘kill’.
If a message similar to “low swap: killing largest compressed process with pid 56789 (Python) and size 12345 MB” is found, the confirmed issue is an excessive use of memory.
To resolve this, refer to Advanced Configuration: Batch Size, located above.

If an issue occurs with installing either the pytorch or tokenizer libraries (‘torch’ and ‘tokenizers’ respectively) where the files are already installed upon attempting to reinstall the libraries but the libraries are marked as unresolved, attempt to run the files through the terminal using ‘python3 filename.py’. Running files using a run button in an IDE is less likely to work.


