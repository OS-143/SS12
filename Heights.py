import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

d = pd.DataFrame({
'h':[150,160,170,180,190],
'w':[50,60,70,80,90]
})

x = d[['h']]
y = d['w']

xtr,xte,ytr,yte = train_test_split(x,y,test_size=0.3,random_state=0)

print(xtr)
print(xte)

m = LinearRegression()
m.fit(xtr,ytr)

p = m.predict(xte)

print(p)