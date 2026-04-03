# Comparing-Clasifier-Models
machine learning w scikit-learn
I used the wine dataset for this experiment: wine = load_wine()
X = wine.data
y = wine.target
Evaluated 4 supervised classifiers: **Logistic Regression, K-nearest neighbors (KNN), Support 
Vector Machines (SVM) and Random Forrest.**
The wine dataset contains 178 samples, 3 target classes and 13 numerical features showing 
chemical properties of each wine.
Before training, the dataset was split into 2, 80% used for training (training set) and 20% used 
for testing accuracy (test set/unseen data). Feature scaling was also applied using 
StandardScaler: scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test).
This was important for KNN and SVM as they are distance based models and scaling improves 
their performance. Logistic regression performed well because the dataset was relatively small 
and could be linearly separated, the numerical features helped. K-Nearest Neighbours perform 
reasonably well, was not as accurate as the rest with an accuracy score of 0.944, the data set 
class structure was clustered properly, but KNN performance is dependent on choice of k and 
scaling (it is sensitive to noise). SVM with RBF kernel performed strong (can model non linear
decision boundaries effectively). Random Forest achieved good results too, accuracy 1.0 just as 
SVM and logistic regression.
However, Logistic regression is the overall best, it is accurate, very scalable and less 
computationally expensive (low memory usage) as the rest. The data set structure favors linear 
separation, the other models, which rely heavily on distance or non linear decision boundaries 
did not provide additional performance benefits, in this case (for this dataset which is linearly 
separable), the simpler model outperformed the complex ones in all aspects, this shows that 
sometimes going simpler can be better, of course depending on the data set like in this case
where the dataset characteristics align with their assumptions.
