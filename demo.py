from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
x,y=load_iris(return_X_y=True)
a,b,c,d=train_test_split(x,y,test_size=.25,stratify=y,random_state=42)
model=make_pipeline(StandardScaler(),LogisticRegression(max_iter=500))
model.fit(a,c)
print(classification_report(d,model.predict(b)))
