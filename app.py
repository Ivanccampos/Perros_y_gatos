import streamlit as st
import tensorflow as tf
from PIL import Image
import numpy as np

# Configuración de la página
st.set_page_config(page_title="Detector de Perros y Gatos", page_icon="🐶")

@st.cache_resource
def load_my_model():
    # Cargamos el modelo (asegúrate de que el nombre coincida con tu archivo .h5)
    return tf.keras.models.load_model('modelo_perros_gatos.h5')

model = load_my_model()

st.title("🐾 ¿Perro o Gato?")
st.write("Sube una foto y mi red neuronal te dirá qué animal es.")

# Componente para subir archivos
uploaded_file = st.file_uploader("Elige una imagen...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # 1. Mostrar la imagen al usuario
    image = Image.open(uploaded_file)
    st.image(image, caption='Imagen subida', use_container_width=True)
    
    st.write("Clasificando...")
    
    # 2. Preprocesamiento (Igual que en tu entrenamiento)
    # Redimensionar a 150x150
    img_resized = image.resize((150, 150))
    # Convertir a array de numpy
    img_array = np.array(img_resized)
    # Normalizar (0-1)
    img_array = img_array / 255.0
    # Añadir dimensión de batch [1, 150, 150, 3]
    img_array = np.expand_dims(img_array, axis=0)
    
    # 3. Predicción
    prediction = model.predict(img_array)
    probabilidad = prediction[0][0]
    
    # 4. Mostrar resultados con estilo
    if probabilidad > 0.5:
        st.success(f"Es un **PERRO** (Confianza: {probabilidad*100:.2f}%)")
    else:
        st.info(f"Es un **GATO** (Confianza: {(1-probabilidad)*100:.2f}%)")
