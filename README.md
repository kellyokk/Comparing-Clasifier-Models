# Comparing-Classifier-Models
machine learning w scikit-learn

I used the wine dataset for this experiment: wine = load_wine():

X = wine.data
y = wine.target

Evaluated 4 supervised classifiers: **Logistic Regression, K-nearest neighbors (KNN), Support 
Vector Machines (SVM) and Random Forrest.**

The wine dataset contains 178 samples, 3 target classes and 13 numerical features showing 
chemical properties of each wine.

Before training, the dataset was split into 2, 80% used for training (training set) and 20% used 
for testing accuracy (test set/unseen data). 

I showed the perfomance of KNN and SVM without feature scaling vs with feature scaling, they are distance based model so 
Feature scaling improves their performance 

StandardScaler: scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test).

After training the models and testing, I got the best model based of accuracy: Logistic Regression.

Logistic regression performed well because the wine dataset is relatively small 
and linearly separated, the numerical features helped. K-Nearest Neighbours perform 
reasonably well, was not as accurate as the rest, had an accuracy score of 0.944, the data set 
class structure was clustered properly, however, KNN performance is dependent on choice of k and 
scaling (it is sensitive to noise). SVM with RBF kernel performed strong (can model non linear
decision boundaries effectively), but it is also dependent on scaling. 
Random Forest achieved good results too, accuracy 1.0 just as SVM and logistic regression.

Although, Logistic regression came out overall best as it is accurate, very scalable and less 
computationally expensive (low memory usage) as the rest, the data set structure favors linear 
separation, so I was curious to compare logistic regression against random forrest on a non-linearly seperable dataset.

I chose the make_moon data set which has overlaps and is a perfect dataset for this experiment.
Following the same steps as before, I loaded the data set, split it 80% for training and 20% for testing,
I built the pipeline for both classifiers, then trained the model with the data. I compared the models based on the classification report
(model accuracy). Random Forest performed significantly better then logistic regression and the confusion matrix showed there were
no false positives and only 3 false negatives which is a great performance.
