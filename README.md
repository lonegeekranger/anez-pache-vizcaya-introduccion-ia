# Simulación de Enfoques Simbólico, Subsimbólico e Híbrido para la Predicción de Fuga de Clientes

## Que hace este cóldigo?

- Genera 1,000,000 clientes con características aleatorias.
- Ejecuta predicción simbólica y subsimbólica basada en las reglas y modelo definidos.
- Crea un modelo híbrido simple que utiliza las features + salida simbólica para predecir la salida subsimbólica (como proxy).
- Muestra las cantidades y porcentajes de clientes predichos en fuga por cada enfoque y sus coincidencias.
- Reporta tiempo usado en cada etapa para orientación práctica.

## Requisitos

- Python 3.8+
- Las librerías especificadas en `requirements.txt`.

## Instalación

1.  Clona o descarga este repositorio.
2.  Crea un entorno virtual (recomendado):
    ```bash
    python -m venv venv
    source venv/bin/activate  # En Windows: venv\Scripts\activate
    ```
3.  Instala las dependencias:
    ```bash
    pip install -r requirements.txt
    ```

## Uso

Para ejecutar la simulación completa con el dataset de 1,000,000 de clientes (como en el anexo), ejecuta el script principal desde el directorio raíz:

```bash
python main.py
```
