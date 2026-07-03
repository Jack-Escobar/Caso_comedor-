# Guía de Contribución

¡Gracias por tu interés en contribuir al proyecto! Este documento describe el flujo de trabajo para colaborar.

## Requisitos previos

1. Tener Python 3.10+ instalado.
2. GPU con CUDA 12.x (opcional para contribuciones de código sin entrenamiento).
3. Cuenta en [Roboflow](https://roboflow.com) si necesitas acceder al dataset.

## Configuración del entorno de desarrollo

```bash
# 1. Fork y clonar
git clone https://github.com/<tu-usuario>/Caso_comedor_U.git
cd Caso_comedor_U

# 2. Crear entorno virtual
python -m venv .venv
.venv\Scripts\activate       # Windows
# source .venv/bin/activate  # Linux/macOS

# 3. Instalar PyTorch (CUDA)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# 4. Instalar dependencias
pip install -r requirements.txt

# 5. Configurar credenciales
Copy-Item .env.example .env  # Windows
# cp .env.example .env       # Linux/macOS
# → Editar .env con tu API Key de Roboflow
```

## Flujo de trabajo con ramas

```
main          ← rama principal estable
└── feature/  ← nuevas funcionalidades
└── fix/      ← corrección de errores
└── docs/     ← cambios en documentación
```

## Convenciones de commits

Seguimos [Conventional Commits](https://www.conventionalcommits.org/es/):

```
feat: añadir soporte para nueva clase de segmentación
fix: corregir cálculo de DPA cuando mask tiene solo ceros
docs: actualizar sección de instalación en README
refactor: extraer función de visualización a utils.py
```

## ¿Cómo reportar un problema?

Abre un [Issue](https://github.com/<tu-usuario>/Caso_comedor_U/issues) describiendo:
- Versión de Python y PyTorch
- Pasos para reproducir el error
- Output del error completo

## Seguridad

**Nunca** incluyas tu `ROBOFLOW_API_KEY` ni ninguna credencial en el código fuente o en un commit. Usa siempre el archivo `.env` (que está en `.gitignore`).
