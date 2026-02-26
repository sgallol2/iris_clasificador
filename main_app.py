import streamlit as st
import pandas as pd
from sklearn import datasets
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import plotly.express as px
import seaborn as sns
import matplotlib.pyplot as plt

# Configuración de la página
st.set_page_config(page_title="Iris Classifier Pro", layout="wide")

# Título y Descripción
st.title("🌿 Clasificador Pedagógico: Dataset Iris")
st.markdown("""
Esta aplicación permite explorar cómo un modelo de Machine Learning aprende a clasificar flores basándose en sus medidas.
Ajusta los parámetros en la barra lateral y observa cómo cambia el desempeño.
""")

# --- BARRA LATERAL (SIDEBAR) ---
st.sidebar.header("⚙️ Configuración del Modelo")

def user_input_parameters():
    n_estimators = st.sidebar.slider("Número de árboles (n_estimators)", 10, 100, 50)
    test_size = st.sidebar.slider("Tamaño de prueba (%)", 10, 50, 20) / 100
    random_state = st.sidebar.number_input("Semilla aleatoria (Random State)", value=42)
    return n_estimators, test_size, random_state

n_estimators, test_size, random_state = user_input_parameters()

# --- CARGA DE DATOS ---
iris = datasets.load_iris()
df = pd.DataFrame(iris.data, columns=iris.feature_names)
df['target'] = iris.target
target_names = iris.target_names

# --- ENTRENAMIENTO ---
X = iris.data
y = iris.target
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=random_state)

clf = RandomForestClassifier(n_estimators=n_estimators, random_state=random_state)
clf.fit(X_train, y_train)
y_pred = clf.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

# --- VISUALIZACIÓN DE DESEMPEÑO ---
col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("📊 Métricas de Desempeño")
    st.metric(label="Precisión del Modelo (Accuracy)", value=f"{accuracy:.2%}")
    
    st.text("Reporte de Clasificación:")
    report = classification_report(y_test, y_pred, target_names=target_names, output_dict=True)
    st.dataframe(pd.DataFrame(report).transpose())

with col2:
    st.subheader("📉 Matriz de Confusión")
    cm = confusion_matrix(y_test, y_pred)
    fig_cm, ax = plt.subplots()
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=target_names, yticklabels=target_names)
    plt.xlabel('Predicción')
    plt.ylabel('Real')
    st.pyplot(fig_cm)

st.divider()

# --- INTERFAZ DE PREDICCIÓN EN TIEMPO REAL ---
st.subheader("🧪 ¡Pon a prueba el modelo!")
st.write("Mueve los deslizadores para crear una flor 'ficticia' y ver qué especie predice el modelo.")

p_col1, p_col2 = st.columns([1, 2])

with p_col1:
    s_length = st.slider("Largo del Sépalo (cm)", 4.0, 8.0, 5.8)
    s_width = st.slider("Ancho del Sépalo (cm)", 2.0, 4.5, 3.0)
    p_length = st.slider("Largo del Pétalo (cm)", 1.0, 7.0, 4.3)
    p_width = st.slider("Ancho del Pétalo (cm)", 0.1, 2.5, 1.3)
    
    input_data = [[s_length, s_width, p_length, p_width]]
    prediction = clf.predict(input_data)
    prediction_proba = clf.predict_proba(input_data)

with p_col2:
    res_class = target_names[prediction[0]]
    st.info(f"### La flor predicha es: **{res_class.upper()}**")
    
    # Gráfico de probabilidades
    prob_df = pd.DataFrame(prediction_proba, columns=target_names)
    fig_prob = px.bar(prob_df.T, title="Probabilidad por Clase", 
                      labels={'index': 'Especie', 'value': 'Probabilidad'},
                      color=prob_df.T.index)
    st.plotly_chart(fig_prob, use_container_width=True)
