import pandas as pd
import pickle 
import numpy as np
import streamlit as st

# load the pickle file 
data= pickle.load(open('/Users/adityayadav/Desktop/ DS  Nareshit/All_Projects/K_means_clustring/model.pkl','rb'))

st.title('Purpose of the Customers')

st.write('This app is predicting customer spending category by Kmeans model')

# to noted the amount those who total income of the person
annual_income= st.number_input('Annual income is:', min_value=20.0, max_value= 200.0,step=0.5)
# to noted the amount those who spending money category
spending_amount= st.number_input('Spending money is (1-150):', min_value=1.0, max_value= 150.0)

# to clicked the button and predicting the customer category
if st.button('Predict customer category'):
    input_data=np.array([[annual_income, spending_amount]])
    predicting= data.predict(input_data)
    st.success(f'The total income of customer is {annual_income} and spending on category {spending_amount} is: {predicting[0]}')

st.write('Predicting the customer category in the mall!!')  
st.write('Note - If the predicting value is 1 then gives special treatment otherwise does not')  
