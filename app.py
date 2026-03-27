
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, roc_curve
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

st.set_page_config(layout="wide")
st.title("🚀 Snack Subscription Intelligence Dashboard")

file = st.file_uploader("Upload dataset", type=["csv"])

if file:
    df = pd.read_csv(file)
    st.dataframe(df.head())

    le = LabelEncoder()
    df_enc = df.apply(lambda col: le.fit_transform(col.astype(str)))

    tabs = st.tabs(["📊 Dashboard","🤖 ML Models","🎯 Prediction"])

    with tabs[0]:
        st.subheader("Descriptive Insights")
        st.plotly_chart(px.histogram(df, x="Age"))
        st.plotly_chart(px.box(df, x="Income", y="Monthly_Spend"))
        st.plotly_chart(px.histogram(df, x="Subscription_Likelihood"))
        st.plotly_chart(px.scatter(df, x="Income", y="Monthly_Spend", color="Subscription_Likelihood"))

    with tabs[1]:
        X = df_enc.drop(columns=["Subscription_Likelihood"])
        y = df_enc["Subscription_Likelihood"]

        X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.2)

        clf = RandomForestClassifier()
        clf.fit(X_train,y_train)
        pred = clf.predict(X_test)

        st.write("Accuracy:",accuracy_score(y_test,pred))
        st.write("Precision:",precision_score(y_test,pred,average='weighted'))
        st.write("Recall:",recall_score(y_test,pred,average='weighted'))
        st.write("F1:",f1_score(y_test,pred,average='weighted'))

        prob = clf.predict_proba(X_test)[:,1]
        fpr,tpr,_ = roc_curve(y_test,prob,pos_label=1)
        st.plotly_chart(px.area(x=fpr,y=tpr,title="ROC Curve"))

        # clustering
        kmeans = KMeans(n_clusters=4)
        cl = kmeans.fit_predict(X)
        pca = PCA(n_components=2)
        red = pca.fit_transform(X)
        st.plotly_chart(px.scatter(x=red[:,0],y=red[:,1],color=cl.astype(str),title="Customer Segments"))

        # regression
        y_reg = df_enc["Monthly_Spend"]
        reg = RandomForestRegressor()
        reg.fit(X_train,y_reg.iloc[X_train.index])
        pr = reg.predict(X_test)
        st.plotly_chart(px.scatter(x=y_reg.iloc[X_test.index],y=pr,title="Regression"))

    with tabs[2]:
        st.subheader("Predict New Customer")
        inp = {}
        for col in X.columns:
            inp[col] = st.selectbox(col, df[col].unique())
        if st.button("Predict"):
            inp_df = pd.DataFrame([inp])
            inp_enc = inp_df.apply(lambda col: le.fit_transform(col.astype(str)))
            out = clf.predict(inp_enc)[0]
            st.success(f"Prediction: {out}")
