import os
import pandas as pd
import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score

try:
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers
    TENSORFLOW_AVAILABLE = True
except Exception:
    TENSORFLOW_AVAILABLE = False

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

st.set_page_config(page_title='Loan Approval Predictor', page_icon='💰', layout='centered')
st.title('Loan Approval Prediction App')
st.write('Enter applicant details to predict whether the loan will be approved.')

@st.cache_resource
def train_model():
    df = pd.read_csv(os.path.join(BASE_DIR, 'loan.csv'))
    X = df.drop(columns=['Loan Approved'])
    y = df['Loan Approved'].astype(int)

    categorical_cols = X.select_dtypes(include=['object', 'string']).columns.tolist()
    numeric_cols = X.select_dtypes(exclude=['object', 'string']).columns.tolist()

    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])
    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(handle_unknown='ignore'))
    ])

    preprocessor = ColumnTransformer(transformers=[
        ('num', numeric_transformer, numeric_cols),
        ('cat', categorical_transformer, categorical_cols)
    ])

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    if TENSORFLOW_AVAILABLE:
        X_train_prep = preprocessor.fit_transform(X_train)
        X_test_prep = preprocessor.transform(X_test)

        model = keras.Sequential([
            layers.Input(shape=(X_train_prep.shape[1],)),
            layers.Dense(128, activation='relu'),
            layers.Dropout(0.2),
            layers.Dense(64, activation='relu'),
            layers.Dense(1, activation='sigmoid')
        ])
        model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
        model.fit(X_train_prep, y_train, epochs=60, batch_size=32, verbose=0)
        acc = model.evaluate(X_test_prep, y_test, verbose=0)[1]
        return model, preprocessor, acc, 'TensorFlow Neural Network'

    from sklearn.ensemble import RandomForestClassifier
    model = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', RandomForestClassifier(random_state=42, n_estimators=200))
    ])
    model.fit(X_train, y_train)
    acc = accuracy_score(y_test, model.predict(X_test))
    return model, preprocessor, acc, 'Random Forest'

model, preprocessor, accuracy, model_name = train_model()

st.success(f'Model type: {model_name} | Test accuracy: {accuracy:.2%}')

with st.form('prediction_form'):
    gender = st.selectbox('Gender', ['Female', 'Male'])
    married = st.selectbox('Married', ['Yes', 'No'])
    dependents = st.selectbox('Dependents', ['0', '1', '2', '3+'])
    education = st.selectbox('Education', ['Graduate', 'Not Graduate'])
    self_employed = st.selectbox('Self Employed', ['No', 'Yes'])
    property_area = st.selectbox('Property Area', ['Rural', 'Semiurban', 'Urban'])
    home_ownership = st.selectbox('Home Ownership', ['Own', 'Mortgage', 'Rent'])
    loan_purpose = st.selectbox('Loan Purpose', ['Home', 'Education', 'Car', 'Personal', 'Business', 'Debt Consolidation'])
    age = st.number_input('Age', min_value=18, max_value=100, value=35)
    applicant_income = st.number_input('Applicant Income ($)', min_value=0, max_value=1000000, value=5000)
    coapplicant_income = st.number_input('Coapplicant Income ($)', min_value=0, max_value=1000000, value=1000)
    loan_amount = st.number_input('Loan Amount ($000)', min_value=0, max_value=1000, value=100)
    loan_term = st.number_input('Loan Term (months)', min_value=0, max_value=500, value=360)
    credit_history = st.selectbox('Credit History', [0, 1])
    credit_score = st.number_input('Credit Score', min_value=300, max_value=850, value=650)
    employment_years = st.number_input('Employment Years', min_value=0, max_value=50, value=5)
    existing_loans = st.number_input('Existing Loans', min_value=0, max_value=10, value=1)

    submitted = st.form_submit_button('Predict Loan Approval')

if submitted:
    input_df = pd.DataFrame([{
        'Gender': gender,
        'Married': married,
        'Dependents': dependents,
        'Education': education,
        'Self Employed': self_employed,
        'Property Area': property_area,
        'Home Ownership': home_ownership,
        'Loan Purpose': loan_purpose,
        'Age': age,
        'Applicant Income($)': applicant_income,
        'Coapplicant Income($)': coapplicant_income,
        'Loan Amount($000)': loan_amount,
        'Loan Term(months)': loan_term,
        'Credit History': credit_history,
        'Credit Score': credit_score,
        'Employment Years': employment_years,
        'Existing Loans': existing_loans
    }])

    if model_name == 'TensorFlow Neural Network':
        prepared = preprocessor.transform(input_df)
        prediction = (model.predict(prepared, verbose=0)[0][0] >= 0.5).astype(int)
        probability = float(model.predict(prepared, verbose=0)[0][0])
    else:
        prediction = model.predict(input_df)[0]
        probability = model.predict_proba(input_df)[0][1]

    if prediction == 1:
        st.success(f'Predicted outcome: Approved with {probability:.2%} probability')
    else:
        st.error(f'Predicted outcome: Rejected with {1 - probability:.2%} probability')
