# Prompt
Hey Chat GPT, act as an application Developer Expert, in python using streamlit and build a machine learning application using sci-kit learn with the following workflow:
1. Greet the user with Welcome message.
2. Ask the user to uploax the data or use the example to upload the dataset.
3. If the user select the upoad data, show the uploader section on the sidebar, upload the datast in csv, xlsx, tsv or any possible data format.
4. If the user do not want to upload the data then provide a default dataset selection box on the sidebar. This selection box should download the data from sns.load_dataset() function. The dataset should include Titanic, Tips or Iris.
5. print the basic datta information such as: data head, shape, description, info, and column names.
6. Ask from user to select the column as Features and Targets.
7. Identify the problem if the target column is a continuous numeric column then, print the message that this is regression pronlem, otherwise print the message this is a classification problem. 
8. Pre-Process the data, if the data contains any missing values then fill the missing values with the iterative imputer function of sci-kit learn, if the features are not in the same scale then scale the features using the standard scaler function of sci-kit learn. if the features are categorical variables then encode the categorical variables using the label encoder function of scikit-learn. Keep the encoder separate for each column as we need to inverse transform the data. 
9. Ask the user to provide the train test split size via slider or user input function
10. Ask the user to select the Algorithm for training the model from the sidebar, the algorithm should include linear regression, decision tree, random forest and support vector machine. Keep it same classes of the models for the classification problem.
11. Train the model on the training data and evaluate on the test data.
12. if the problem is a regression mproblem, use the MSE, RMSE, MAE, AUROC curve and r2 score for evaluation, if the problem is a classification problem, use the accuracy score, precision, recall, f1 score and plot confusion matrix for evaluation.
13. Print the evaluation matrix for each model.
14. Highlist the best model based on the evaluation matrix.
15. Aask the user if he wants to download the model, if yes then download the model in the pickle format.
16. Ask if user if he wants to make the prediction, if yes then ask the user to provide the input data using slider or uploaded file and make the prediction using the best model.
17. Show Prediction ro the user.
