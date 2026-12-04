# Contexto Maestro del Proyecto de Grado (Single Source of Truth)

> **Propósito de este documento:** Consolidar en un único archivo autocontenido el contexto académico, regulatorio, físico, matemático, computacional y estratégico del proyecto de grado. Cualquier integrante del equipo, asesor o agente de inteligencia artificial que lea este documento debe quedar completamente informado del alcance, las decisiones tomadas, las decisiones descartadas y la arquitectura técnica exacta del sistema sin ambigüedades.

---

## 1. Ficha Técnica Oficial

| Campo | Especificación Oficial |
| :--- | :--- |
| **Institución** | Universidad Autónoma de Bucaramanga (UNAB) |
| **Programa** | Ingeniería en Energía y Sostenibilidad |
| **Documento base oficial** | [Degree_Project_Proposal.pdf](./Degree_Project_Proposal.pdf) |
| **Título oficial (EN)** | *A Physics-Informed Deep Learning Model for Monthly Electricity Price Forecasting in the Colombian Wholesale Electricity Market (MEM)* |
| **Título equivalente (ES)** | *Modelo de Aprendizaje Profundo Physics-Informed para el Pronóstico Mensual del Precio de la Electricidad en el Mercado de Energía Mayorista Colombiano (MEM)* |
| **Autores** | Andrés Felipe Maestre Badillo (`U00071243`, `amaestre422@unab.edu.co`) y Santiago Galvis Correa (`sgalvis710@unab.edu.co`) |
| **Director** | Cesar Giovanni Acevedo Arenas |
| **Curso / Periodo base** | Critical Thinking and Inquiry — NRC `60816`, Periodo `202610` (Prof. Mario J. Acero Caballero) |
| **Naturaleza del proyecto** | Investigación aplicada y computacional de carácter cuantitativo-experimental (sin sujetos humanos; 100% fuentes secundarias públicas) |

---

## 2. Contexto del Problema, Fundamento Físico y Enfoque de Mercado

### 2.1 Estructura física del Mercado de Energía Mayorista (MEM)
El MEM colombiano —operado por **XM S.A. E.S.P.** y regulado por la **CREG** bajo el marco de las **Leyes 142 y 143 de 1994** y la planeación de la **UPME**— presenta una particularidad estructural determinante: **aproximadamente dos terceras partes (~65%–70%) de su capacidad instalada es hidroeléctrica**, operando bajo despacho económico por orden de mérito (costo marginal):

1. **Régimen normal / húmedo:** La planta marginal suele ser hidráulica; el precio de bolsa (`PrecBolsNaci`) es bajo y relativamente estable.
2. **Régimen de escasez / seco:** Cuando el nivel de los embalses cae por debajo de umbrales críticos, el sistema exige mayor despacho térmico (gas natural, carbón y, en casos extremos, combustibles líquidos), disparando el precio de forma **fuertemente no lineal, bimodal y asimétrica a la derecha**.

Episodios críticos de referencia en Colombia dentro de la ventana histórica del estudio (~2000–2025): **El Niño 2009–2010**, **El Niño 2015–2016** y **El Niño 2023–2024**.

### 2.2 Cadena causal física (ENSO $\rightarrow$ Precio)
El fenómeno **El Niño–Oscilación del Sur (ENSO)**, monitoreado mediante el **Índice Oceánico de El Niño (ONI)** de la NOAA (media móvil trimestral de anomalías SST en la región Niño 3.4, con umbrales $\ge +0.5^\circ\text{C}$ para El Niño y $\le -0.5^\circ\text{C}$ para La Niña durante al menos 5 trimestres traslapados consecutivos), gobierna la hidrología colombiana con rezagos de varios meses:

$$\text{ONI} \uparrow \;\longrightarrow\; \text{Precipitación} \downarrow \;\longrightarrow\; \text{Aportes hídricos} \downarrow \;\longrightarrow\; \text{Volumen útil de embalses} \downarrow \;\longrightarrow\; \text{Generación térmica} \uparrow \;\longrightarrow\; \text{Precio de bolsa} \uparrow$$

Los modelos puramente autorregresivos o *data-driven* de corto plazo fallan precisamente durante la transición hacia eventos de escasez porque dependen de la inercia histórica reciente del precio e ignoran la degradación acumulada de las reservas hídricas y los costos térmicos marginales.

### 2.3 Precisión regulatoria sobre el Precio de Escasez
En la propuesta original se menciona el *precio de escasez* como un "tope regulatorio" (*regulatory cap*). Técnicamente conviene mantener la precisión exacta ante jurados del sector eléctrico:
- El **precio de bolsa sí puede superar el Precio de Escasez** (de Activación, vigente tras los ajustes al Cargo por Confiabilidad desde CREG 071 de 2006 y modificaciones posteriores como 2017).
- Lo que limita el Precio de Escasez es el **precio máximo al que se remunera la energía cubierta por Obligaciones de Energía Firme (OEF)** cuando el precio de bolsa supera dicho umbral.
- En el modelado, el Precio de Escasez actúa como un **marcador estructural de régimen crítico** (la razón $P_{\text{bolsa}} / P_{\text{escasez}}$ permite identificar episodios de estrés de manera comparable a través de los años).

### 2.4 Enfoque explícito en el Mercado No Regulado
Aunque las comercializadoras atienden demanda regulada y no regulada, **este proyecto enfoca su lectura de señales de mercado y contratos en el Mercado No Regulado**:
- En el **Mercado Regulado**, la contratación de mediano y largo plazo está regida por convocatorias públicas normadas (p. ej., Res. CREG 130 de 2019), por lo que sus precios promedio históricos reflejan contratos firmados con años de anterioridad y exhiben alta inercia.
- En el **Mercado No Regulado**, los contratos bilaterales se negocian libremente y actualizan con mayor rapidez las expectativas de hidrología y costos térmicos.
- Por ello, se incorpora el **Precio Promedio de Contratos del Mercado No Regulado** (`PrecPromContNoRegu` en XM) como variable candidata principal de expectativas de mercado, y se descarga de forma complementaria el **Precio Promedio de Contratos del Mercado Regulado** (`PrecPromContRegu`) únicamente como señal diagnóstica/diferencial (*spread* entre mercados) para verificar mediante selección de características si aporta información faltante sin sesgar el modelo.

---

## 3. Objetivos Oficiales y Frontera de Alcance

### 3.1 Objetivos aprobados en la propuesta oficial
- **Objetivo General:** Desarrollar y validar un modelo de aprendizaje profundo *physics-informed* para pronosticar el precio mensual de la electricidad en el Mercado de Energía Mayorista colombiano (MEM) a partir de fundamentos hidroclimáticos, de oferta y de demanda, y evaluar su precisión frente a modelos de referencia (*benchmark*), con especial atención a su desempeño bajo condiciones de escasez (El Niño).
- **Objetivo Específico 1:** Construir un pipeline de ingesta de datos y un proceso de ingeniería de características que recupere y prepare las variables explicativas mensuales (series hidroclimáticas, de oferta, de demanda y de mercado) desde XM, NOAA y DANE, y defina la variable objetivo mensual de precio.
- **Objetivo Específico 2:** Desarrollar y entrenar un modelo de aprendizaje profundo (LSTM/GRU) para el pronóstico mensual de precios usando las variables físicas seleccionadas, y compararlo frente a referentes estadísticos (modelo Estacional Ingenuo y modelo SARIMA/SARIMAX).
- **Objetivo Específico 3:** Validar la precisión y robustez del modelo (RMSE, MAE, MAPE) mediante una prueba de estrés explícita sobre los periodos de escasez de El Niño, y analizar la importancia relativa de las variables explicativas.

### 3.2 Frontera estricta de alcance: Parte 1 (Tesis) vs. Trabajo Futuro (Parte 2)

Para proteger el rigor académico y evitar depender de datos confidenciales de empresas, se mantiene una separación estricta entre el alcance de la **Tesis de Grado (Parte 1)** y el desarrollo comercial futuro (**Parte 2**):

| Dimensión | **Parte 1: Proyecto de Grado (UNAB)** — *Alcance Actual* | **Parte 2: Trabajo Futuro / Producto B2B** — *Fuera de Alcance* |
| :--- | :--- | :--- |
| **Propósito** | Pronosticar nivel esperado, bandas probabilísticas (cuantiles) y dinámica de saltos del precio de bolsa a múltiples horizontes (15 días a 6 meses, conciliado con mensual), explicando el peso físico de cada variable por temporalidad. | Usar las salidas de la Parte 1 para optimizar portafolios de contratación bilateral vs. exposición a bolsa de comercializadoras específicas. |
| **Datos de entrada** | **100% públicos** (XM/Sinergox, NOAA, DANE y fuentes públicas de combustibles). Cero datos privados. | Datos privados de comercializadoras: curva `DemaCome`, contratos vigentes, precios pactados, modalidad (Pague lo Contratado/Demandado) y límites de liquidez. |
| **Arquitectura** | **Physics-Informed LSTM/GRU** (regularización física estilo PINN + salidas cuantílicas), módulo de saltos **TVTP-MRS dependiente de embalses + severidad de cola**, selección por horizonte y benchmarks (**Estacional Ingenuo, SARIMA/SARIMAX, Chronos-2 zero-shot**). | Optimización endógena con **Decision-Focused Learning (DFL)**, simulación estocástica sobre cartera real y minimización de $\text{CVaR}$ del *Decision Regret*. |
| **Métricas** | Estadísticas y físicas: RMSE, MAE, MAPE, Diebold–Mariano ($DM$), Pinball Loss, cobertura de cuantiles, error en días de salto ($N_w$) y severidad ($J_w$), plus SHAP / Ablación / Permutation Importance. | Financieras de cartera: Costo total del portafolio (COP), *Spread* realizado, *Decision Regret* monetario y $\text{CVaR}_{95\%}$ financiero. |
| **Restricción explícita** | **NO** diseña reglas de trading, asignación óptima de $\alpha$ ni gestión de portafolio; entrega predicciones ricas y calibradas listas para alimentar cualquier optimizador futuro. | Personalización por perfil de riesgo y bitácora operativa de compras de emergencia. |

### 3.3 Registro histórico de decisiones descartadas y su justificación

| Elemento descartado / corregido | Motivo técnico de la decisión |
| :--- | :--- |
| **PIB trimestral del DANE** | Rezago de publicación de ~2 meses obliga a interpolar o introduce *look-ahead bias*. Se reemplaza por el **ISE mensual** (con rezago explícito de publicación de ~45–50 días / 2 meses). |
| **Modelo aditivo $P_t = T_{\text{LSTM}} + V_{\text{KNN}}$** | En el MEM la volatilidad no es aditiva ni independiente del nivel: explota de forma multiplicativa y no lineal cuando los embalses cruzan umbrales críticos. |
| **Tasa de cambio (TRM)** | Excluida del conjunto base para preservar parsimonia en muestras acotadas, dado que su efecto ya ingresa parcialmente vía precios de combustibles indexados. |
| **Transformers entrenados desde cero / MLPs / CNN-1D profundos** | Alto riesgo de *overfitting* con ~300 meses (~600 quincenas). Se mantiene LSTM/GRU parsimoniosa (1–2 capas, 16–64 unidades) como núcleo entrenado, y se evalúa **Chronos-2** únicamente como *benchmark preentrenado zero-shot*. |
| **Validación *k-fold* aleatorio** | Prohibido en series de tiempo por fuga temporal (*data leakage*). Se exige exclusivamente *walk-forward* de ventana expansiva. |
| **Eliminación de *outliers* de precio alto** | Los picos de escasez son el fenómeno central de estudio; nunca se eliminan ni recortan, solo se corrigen errores manifiestos de captura/registro. |
| **Umbrales y modelos sobre pesos nominales sin deflactar** | Entre 2000 y 2025 la inflación acumulada altera en más de 3x el nivel nominal del peso colombiano; 150 COP/kWh en 2003 y en 2024 representan regímenes completamente distintos. **Todas las series monetarias se modelan deflactadas por IPP** (y se reconvierten a nominal si se requiere). |
| **Pronóstico puntual *ex-ante* a 12 meses** | Descartado como horizonte central por la barrera de predictibilidad de primavera del ENSO más allá de 6 meses; los horizontes operativos se fijan desde **15 días hasta 6 meses** (dejando 12 meses únicamente como posible análisis de escenarios condicionales). |
| **DMM neuronal completo desde cero para saltos** | Con ~20 años de datos, un Deep Markov Model completo sobreparametriza las transiciones; se adopta un **Markov Regime-Switching dependiente de embalses (TVTP-MRS)**, versión parsimoniosa, interpretable y estadísticamente tratable. |

---

## 4. Arquitectura Temporal Unificada (Resoluciones y Horizontes)

Para resolver la limitación de tamaño de muestra mensual (~240–300 puntos) y al mismo tiempo capturar la dinámica quincenal de las comercializadoras y los saltos diarios sin romper la conciliación con el objetivo mensual de la propuesta, el proyecto opera sobre **tres resoluciones acopladas**:

1. **Resolución Horaria / Diaria (Capa de extracción física y saltos):**
   - `PrecBolsNaci` horario de XM se agrega a serie **diaria** y se usa para calcular exactamente, dentro de cada ventana $w$:
     - Promedio real del precio ($\bar{P}_w$),
     - Volatilidad intraventana ($\sigma_w$),
     - Cuantil alto intraventana ($P_{90,w}$ y $P_{\max,w}$),
     - Conteo empírico de días en régimen de salto ($N_w$) y severidad de exceso ($J_w$).
   - Además, la serie diaria deflactada alimenta la calibración del módulo de saltos **TVTP-MRS**.

2. **Resolución Base de Modelado — Quincena Calendario (24 quincenas/año):**
   - Cada mes calendario se divide en exactamente dos quincenas:
     - `Q1`: días `1` al `15` (15 días).
     - `Q2`: días `16` al último día del mes (13 a 16 días según el mes/año bisiesto).
   - **Ventajas matemáticas:**
     - **Duplica la muestra de entrenamiento** (~480–600 quincenas frente a ~240–300 meses).
     - Preserva estacionalidad entera exacta ($s = 24$ quincenas/año).
     - Se alinea sin desfases con las series mensuales de NOAA (ONI) y DANE (ISE/IPP).
     - **Conciliación exacta con el objetivo mensual:** el promedio mensual es la media ponderada por días de `Q1` y `Q2`:
       $$\bar{P}_{\text{mes}} = \frac{d_{Q1}\,\bar{P}_{Q1} + d_{Q2}\,\bar{P}_{Q2}}{d_{Q1} + d_{Q2}}$$

3. **Horizontes de Pronóstico (15 días a 6 meses):**
   - La grilla quincenal permite pronosticar la trayectoria completa en pasos de 15 días: $h \in \{1, 2, 3, \dots, 12\}$ quincenas ($0.5, 1.0, 1.5, \dots, 6.0$ meses).
   - Para tablas comparativas principales, prueba de Diebold–Mariano y mapas de importancia de variables (SHAP/ablación), se estandarizan **5 horizontes ancla**:
     - **$h = 1$ (15 días):** horizonte táctico inmediato.
     - **$h = 2$ (1 mes):** horizonte ancla oficial comparable 1-a-1 con SARIMA/SARIMAX mensual de la propuesta.
     - **$h = 4$ (2 meses):** horizonte de contratación bilateral corta.
     - **$h = 6$ (3 meses):** horizonte trimestral donde domina la transición hidrológica.
     - **$h = 12$ (6 meses):** horizonte estacional largo donde dominan ENSO, ciclo bimodal y margen estructural de oferta.

---

## 5. Diccionario Completo de Variables, Fuentes y Reglas Anti-Leakage

### 5.1 Variables base y candidatas

| Categoría | Variable | Fuente | Frecuencia nativa | Rol físico / económico |
| :--- | :--- | :--- | :--- | :--- |
| **Objetivo ($Y$)** | Precio promedio de bolsa (`PrecBolsNaci`) | XM (Sinergox) | Horaria $\rightarrow$ Diaria / Quincenal / Mensual | Precio spot del MEM (modelado deflactado por IPP en COP constantes). |
| **Objetivo auxiliar** | Volatilidad y saltos intraventana ($\sigma_w, P_{90,w}, N_w, J_w$) | Derivada de XM horario/diario | Diaria $\rightarrow$ Quincenal / Mensual | Mide dispersión, frecuencia de días de salto y magnitud de exceso sobre umbral. |
| **Hidroclimática** | Índice Oceánico de El Niño (`ONI`) + tendencia $\Delta\text{ONI}_{3\text{m}}$ | NOAA CPC | Mensual | Indicador macroclimático anticipado del ciclo ENSO. |
| **Hidroclimática** | Volumen útil de embalses (`% volumen útil`) | XM (Sinergox) | Diaria | Energía hidráulica almacenada; variable de estado crítica de escasez. |
| **Hidroclimática** | Aportes hídricos (`% de la media histórica`) | XM (Sinergox) | Diaria | Flujo entrante relativo a la climatología histórica. |
| **Oferta** | Generación / despacho térmico (`GWh`) | XM (Sinergox) | Diaria | Participación de generación térmica que pasa a fijar el precio marginal en verano/sequía. |
| **Oferta** | Capacidad disponible declarada (`MW`) | XM (Sinergox) | Diaria | Suficiencia física del parque generador y margen de reserva. |
| **Oferta** | Precios de combustibles (gas natural y carbón) | XM / UPME / mercado (auditar cobertura) | Mensual / Diaria | Costo variable marginal de la generación térmica. |
| **Demanda** | Demanda eléctrica del SIN (`GWh`) | XM (Sinergox) | Diaria | Presión de carga sobre el balance oferta–demanda. |
| **Demanda** | Indicador de Seguimiento a la Economía (`ISE`) | DANE | Mensual | Control macroeconómico mensual de demanda (aplicado con rezago de publicación). |
| **Mercado** | Precio de bolsa rezagado | XM (Sinergox) | Quincenal / Mensual | Componente autorregresivo de persistencia y reversión a la media. |
| **Mercado** | Precio de escasez (`PrecEsca` / activación) | XM (Sinergox) | Mensual / Diaria | Referencia regulatoria de liquidación de OEF y umbral relativo de escasez. |
| **Mercado (No Reg.)** | Precio Promedio de Contratos No Regulado (`PrecPromContNoRegu`) | XM (Sinergox) | Mensual / Diaria | Expectativa bilateral del segmento objetivo (y diagnóstico opcional vs. `PrecPromContRegu` y *spread*). |
| **Macro / Deflactor** | Índice de Precios al Productor (`IPP`) | DANE | Mensual | Deflactor estándar del sector eléctrico colombiano para llevar precios a COP constantes. |
| **Calendario** | Mes / quincena / codificación cíclica ($\sin, \cos$) | Derivada | Quincenal / Mensual | Captura el régimen bimodal colombiano (dos temporadas secas y dos húmedas al año). |
| **Físicas derivadas** | Déficit de embalse ($V_t - V_{\text{crit}}$), ratio aportes/demanda, margen de reserva, ratio bolsa/escasez | Derivadas (solo con info $\le t$) | Diaria / Quincenal | Amplifican no linealidades cerca de umbrales críticos de escasez. |

### 5.2 Reglas estrictas anti-leakage (obligatorias en todo el código)

1. **Separación estricta *Ex-Ante* vs. *What-If*:** Para cualquier pronóstico *ex-ante* del periodo $t+h$, el modelo solo puede recibir variables observadas o publicadas hasta el instante $t$. Nunca se usan aportes, embalses o combustibles de $t+h$ como entrada de un pronóstico evaluado como *ex-ante* (esa modalidad solo existe en simulaciones explícitas de escenarios *what-if*).
2. **Rezago real de publicación del DANE:** El **ISE** (y la actualización final del **IPP** si aplica) se incorpora con rezago mínimo de **2 meses** (4 quincenas) respecto al corte $t$, reflejando el calendario real de publicación oficial.
3. **Estandarización dentro del *walk-forward*:** Medias y desviaciones estándar ($z$-score o `StandardScaler`), así como puntajes de selección de variables, se ajustan **exclusivamente sobre la ventana de entrenamiento $[1, \dots, t]$** en cada paso del *walk-forward* — nunca sobre la serie completa.
4. **Cobertura histórica real auditada:** Aunque la propuesta menciona ~2000–2025, la ventana maestra común quedará definida por la intersección limpia de las fuentes (p. ej., ISE inicia en 2005 y Precio de Escasez en 2006–2007). Se documentará exactamente el rango final elegido sin imputaciones artificiales masivas hacia atrás.

---

## 6. Arquitectura de Modelado Completa (4 Pilares Integrados)

### 6.1 Pilar 1 — Selección e importancia de variables dependiente del horizonte
Uno de los aportes centrales del proyecto es demostrar cuantitativamente que **los factores que forman el precio cambian según el horizonte temporal**:
- **Corto plazo (15 días – 1 mes):** Predominan la inercia autorregresiva, el nivel actual de embalses (% volumen útil), los aportes recientes, la generación térmica y la cercanía al precio de escasez.
- **Mediano plazo (2 – 3 meses):** Ganan peso la trayectoria/tendencia de embalses, los aportes acumulados, el ONI (transmisión climática con rezago) y el régimen bimodal.
- **Horizonte extendido (6 meses):** La inercia puntual del precio se disipa y dominan el ciclo estacional, el ONI y su variación, la capacidad disponible / margen de reserva, la demanda y el costo de combustibles.

**Metodología de selección e interpretabilidad en 3 capas (por cada horizonte ancla):**
1. **Tamizaje estadístico y no lineal (solo sobre *train*):** Correlación Cruzada por rezagos (**CCF**), **Información Mutua (MI)** (indispensable para relaciones no lineales tipo umbral de embalse), y análisis de redundancia mediante **Spearman / VIF**.
2. **Ablación por bloques físicos:** Medir el incremento en RMSE al retirar cada grupo (Hidroclimática, Oferta, Demanda, Mercado/No Regulado, Calendario).
3. **Explicabilidad post-entrenamiento:** **Permutation Importance** y un **Mapa de Calor SHAP por horizonte ($15\text{d} \rightarrow 1\text{m} \rightarrow 2\text{m} \rightarrow 3\text{m} \rightarrow 6\text{m}$)** que visualice cómo cambia la jerarquía de variables con el tiempo.

### 6.2 Pilar 2 — Modelo Principal: Physics-Informed LSTM/GRU Multi-Horizonte y Probabilístico (Espíritu PINN)

Sobre una arquitectura recurrente parsimoniosa (**LSTM y GRU evaluadas en paralelo**, 1 a 2 capas ocultas, 16 a 64 unidades, *dropout* y *early stopping* para evitar sobreajuste), se construye un modelo verdaderamente *physics-informed* no solo en sus entradas sino en su **función de pérdida y estructura de salida**:

1. **Cabezales de salida duales:**
   - **Salida puntual** ($\hat{y}_{t+h}$) para evaluación directa frente a SARIMAX en RMSE/MAE/MAPE.
   - **Salida cuantílica múltiple** ($\hat{q}^{(\tau)}_{t+h}$ para $\tau \in \{0.10, 0.50, 0.75, 0.90, 0.95\}$) entrenada con **Pinball Loss** (y calibrable adicionalmente con *Conformal Prediction* en validación), entregando incertidumbre lista para aplicaciones futuras de cobertura.

2. **Regularización física en la función de pérdida (PINN-inspired loss):**
   $$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{data}} + \lambda_{\text{mono}}\,\mathcal{L}_{\text{mono}} + \lambda_{\text{scar}}\,\mathcal{L}_{\text{scar}} + \lambda_{\text{q}}\,\mathcal{L}_{\text{no-cross}} + \lambda_{\text{pos}}\,\mathcal{L}_{\text{pos}}$$
   donde:
   - $\mathcal{L}_{\text{data}}$: combinación de MSE / Huber y *Pinball Loss* promedio sobre los cuantiles.
   - $\mathcal{L}_{\text{mono}}$ (**Monotonicidad física vía diferenciación automática `torch.autograd.grad`**): penaliza respuestas físicamente absurdas del modelo respecto a sus derivadas parciales en las variables de estado:
     - $\frac{\partial \hat{y}}{\partial V_t} \le 0$ (menor volumen útil de embalse $\Rightarrow$ mayor o igual precio esperado),
     - $\frac{\partial \hat{y}}{\partial A_t} \le 0$ (menores aportes hídricos $\Rightarrow$ mayor o igual precio esperado),
     - $\frac{\partial \hat{y}}{\partial F_t} \ge 0$ (mayores costos de combustibles $\Rightarrow$ mayor o igual precio esperado).
     $$\mathcal{L}_{\text{mono}} = \mathbb{E}\!\left[\text{ReLU}\!\left(\frac{\partial \hat{y}}{\partial V_t}\right)^2 + \text{ReLU}\!\left(\frac{\partial \hat{y}}{\partial A_t}\right)^2 + \text{ReLU}\!\left(-\frac{\partial \hat{y}}{\partial F_t}\right)^2\right]$$
   - $\mathcal{L}_{\text{scar}}$ (**Consistencia en régimen crítico**): cuando el embalse cruza un umbral de alerta ($V_t < V_{\text{crit}}$), aplica una penalización asimétrica mayor al sub-pronóstico y a desviaciones respecto al piso térmico de escasez, evitando que la red suavice los picos de El Niño.
   - $\mathcal{L}_{\text{no-cross}}$ y $\mathcal{L}_{\text{pos}}$: prohíben el cruce entre cuantiles ($\hat{q}^{(0.10)} \le \hat{q}^{(0.50)} \le \dots \le \hat{q}^{(0.95)}$) y aseguran precios no negativos ($\hat{y} \ge 0$).
   - **Validación por ablación:** Se comparará explícitamente **LSTM/GRU estándar (solo $\mathcal{L}_{\text{data}}$)** contra **Physics-Informed LSTM/GRU ($\mathcal{L}_{\text{total}}$)** para cuantificar la ganancia real de la regularización física en periodos de El Niño.

### 6.3 Pilar 3 — Módulo de Saltos de Precio: Markov Regime-Switching Dependiente de Embalses (TVTP-MRS) + Severidad de Cola

Para responder con rigor *"¿cuántos días en un horizonte habrá saltos de precio y de qué magnitud serán?"* sin caer en la intratabilidad de un Deep Markov Model (DMM) sobreparametrizado ni en el supuesto irreal de saltos independientes (Poisson homogéneo):

1. **Definición consistente del salto diario (en COP constantes deflactados por IPP):**
   - Se definen y comparan dos umbrales $u_d$ físicamente interpretables:
     - **Umbral regulatorio relativo:** $P_d > \gamma \cdot P_{\text{escasez}, d}$ (p. ej., $\gamma \in \{0.85, 1.0\}$) o cruce hacia despacho térmico alto.
     - **Umbral estadístico robusto:** $P_d > P_{90}^{\text{real}}$ histórico de entrenamiento (o exceso sobre media móvil estacional + $k\sigma$).
   - Indicador diario: $I_d = \mathbf{1}_{\{P_d > u_d\}}$.

2. **Modelo de conteo y persistencia de rachas — *Time-Varying Transition Probability Markov Regime-Switching* (TVTP-MRS, Filardo 1994):**
   - Sea $Z_d \in \{0:\text{Régimen Normal/Hídrico},\; 1:\text{Régimen Salto/Escasez}\}$ el estado diario del mercado.
   - La matriz de transición entre días $Q(S_d)$ depende directamente del vector de estado hidroclimático $S_d = [\text{Volumen Útil}_d,\; \text{Aportes}_d,\; \text{ONI}_d,\; \text{Estacionalidad}_d]$:
     $$p_{01}(S_d) = P(Z_d = 1 \mid Z_{d-1} = 0, S_d) = \sigma\!\left(\alpha_0 + \beta_0^\top S_d\right)$$
     $$p_{11}(S_d) = P(Z_d = 1 \mid Z_{d-1} = 1, S_d) = \sigma\!\left(\alpha_1 + \beta_1^\top S_d\right)$$
   - Esto captura de forma natural el **clustering de picos en El Niño** (cuando el embalse cae, $p_{01}$ sube y $p_{11}$ se vuelve cercano a 1, manteniendo rachas térmicas consecutivas).
   - **Proyección sin fuga de datos:** para horizontes futuros de 15 días o $m$ meses, las covariables de transición $S_{d}$ se alimentan con trayectorias/pronósticos *ex-ante* conocidos hasta $t$ y se simulan $M$ cadenas de Markov (p. ej. 5.000 trayectorias) para obtener la distribución completa de días con salto $N_w = \sum_{d \in w} \mathbf{1}_{\{Z_d = 1\}}$ (esperado $\mathbb{E}[N_w]$ e intervalo $P_{10}$–$P_{90}$).

3. **Severidad / Magnitud del salto ($J_d$):**
   - Dado un día en régimen de salto ($Z_d = 1$), se modela el exceso sobre el umbral $J_d = P_d - u_d > 0$ mediante distribuciones de cola asimétrica (**Log-Normal / Gamma** y **Teoría de Valores Extremos — Peaks Over Threshold con Distribución Generalizada de Pareto, GPD**):
     $$G_{\xi, \beta}(y) = 1 - \left(1 + \xi \frac{y}{\beta}\right)^{-1/\xi}$$
   - Se verifica si los parámetros $(\xi, \beta)$ o la media condicional del exceso cambian antes/después de superar el Precio de Escasez, entregando magnitud media esperada $\mathbb{E}[J_d \mid Z_d=1]$, percentil $P_{90}$ de salto y pico máximo esperado de la ventana.

### 6.4 Pilar 4 — Familia de Benchmarks (Clásicos + Estado del Arte)

Todo modelo propuesto se compara en condiciones idénticas de ventana *walk-forward* contra:

1. **Estacional Ingenuo (*Seasonal Naïve*):** $\hat{y}_t = y_{t-24}$ en resolución quincenal (equivalente a $y_{t-12}$ en resolución mensual).
2. **SARIMA univariado y SARIMAX exógeno:** Modelos $(p,d,q)(P,D,Q)_s$ alimentados en SARIMAX con las mismas variables físicas seleccionadas hasta $t$ para aislar con rigor el aporte de la no linealidad y la regularización física de la red recurrente.
3. **Chronos-2 (`amazon/chronos-2`, Amazon Science, 2025) — Benchmark moderno *zero-shot*:**
   - Modelo fundacional de series temporales de 120M parámetros basado en arquitectura *encoder-only* con **Group Attention**, capaz de procesar de forma nativa series multivariadas y **covariables pasadas (*past-only covariates*) + covariables futuras conocidas (*known future covariates*, calendario)** sin entrenamiento específico en los datos del MEM.
   - Se evaluará en dos configuraciones: (a) **Chronos-2 Univariado zero-shot** y (b) **Chronos-2 con covariables físicas pasadas + estacionalidad futura**, comparando su error puntual y cobertura de cuantiles frente a nuestra Physics-Informed LSTM/GRU.
   - **Nota metodológica de rigor científico:** Al ser un modelo preentrenado liberado a fines de 2025, se dejará explícito en la discusión que podría existir exposición indirecta a series públicas globales previas a su fecha de corte, razón por la cual Chronos-2 se posiciona como **referente moderno complementario** y no reemplaza a los benchmarks causales estrictos de la propuesta (Estacional Ingenuo y SARIMA/SARIMAX).

---

## 7. Protocolo de Validación, Métricas y Pruebas de Estrés

### 7.1 Validación *Walk-Forward* y Doble *Stress Test* de El Niño
- **Esquema principal:** *Walk-forward* de ventana expansiva (*expanding window*). En cada paso $t$ se entrena con $[1, \dots, t]$ y se evalúan los horizontes $t+1, t+2, t+4, t+6, t+12$ quincenas (con conciliación mensual exacta).
- **Doble protocolo para El Niño (2015–2016 y 2023–2024):**
  1. **Evaluación cronológica realista:** Desagregando el error del *walk-forward* en régimen normal vs. ventanas oficiales El Niño (2015–2016 y 2023–2024).
  2. **Prueba de estrés ciega estricta:** Entrenar excluyendo ambos episodios históricos de El Niño del conjunto de entrenamiento para comprobar si la regularización física y las variables hidroclimáticas permiten generalizar a un régimen extremo no memorizado.

### 7.2 Métricas de evaluación
- **Precisión puntual (Objetivo Específico 3):**
  $$\text{RMSE} = \sqrt{\frac{1}{n}\sum_{t=1}^{n}(y_t - \hat{y}_t)^2}, \qquad \text{MAE} = \frac{1}{n}\sum_{t=1}^{n}|y_t - \hat{y}_t|, \qquad \text{MAPE} = \frac{100}{n}\sum_{t=1}^{n}\left|\frac{y_t - \hat{y}_t}{y_t}\right|$$
  complementado con **sMAPE** en caso de valores cercanos a cero en análisis de variaciones.
- **Significancia estadística entre modelos:** Prueba de **Diebold–Mariano ($DM$)** por horizonte sobre el diferencial de pérdida $d_t = g(e_{1,t}) - g(e_{2,t})$:
  $$DM = \frac{\bar{d}}{\sqrt{\hat{V}(\bar{d})/n}} \sim \mathcal{N}(0,1)$$
- **Evaluación probabilística (Puente Técnico):** *Pinball Loss* promedio, cobertura empírica de intervalos ($P_{10}$–$P_{90}$) y *Winkler Score*.
- **Evaluación del módulo de saltos (TVTP-MRS + Severidad):** *Brier Score* y *ROC-AUC* en clasificación de días de régimen de salto, MAE/RMSE sobre el conteo de días con salto ($N_w$) y error en severidad media/$P_{90}$ del exceso ($J_w$).

---

## 8. Contrato de Datos, Estructura del Repositorio y Stack Tecnológico

### 8.1 Estructura estándar del repositorio
```text
Trabajo de grado/
├── Degree_Project_Proposal.pdf
├── CONTEXTO_MAESTRO_PROYECTO_GRADO.md
├── PLAN_PRIMER_AVANCE_15_DIAS.md
├── data/
│   ├── raw/                 # Caché local cruda (xm/, noaa/, dane/, fuels/) - sin alterar
│   ├── interim/             # Tablas limpias por fuente (xm_diario, xm_quincenal, ext_quincenal)
│   └── processed/           # master_quincenal.parquet, master_mensual.parquet, mock_quincenal.parquet
├── src/
│   ├── utils/               # Contrato de datos, calendario quincenal, deflación IPP
│   ├── ingestion/           # Scripts independientes por fuente (XM, NOAA, DANE, Combustibles)
│   ├── features/            # Lags, variables físicas derivadas, selección por horizonte (CCF, MI, VIF)
│   ├── models/              # Baselines (Naive, SARIMA/X), Chronos-2, PI-LSTM/GRU, TVTP-MRS
│   ├── evaluation/          # Walk-forward, métricas, Diebold-Mariano, Stress Test, SHAP/Ablación
│   └── eda/                 # Curvas CREG, caracterización de saltos, figuras reproducibles
├── notebooks/               # Exploración y generación de gráficas de análisis
├── reports/                 # Avances en PDF/MD/PPTX y figuras exportadas (300 DPI)
└── tests/                   # Pruebas de contrato de datos y verificación cero-leakage
```

### 8.2 Stack computacional en Python
- **Datos y manipulación:** `pydataxm`, `pandas`, `numpy`, `pyarrow` (formato Parquet), `requests` / `openpyxl`.
- **Estadística y series temporales:** `statsmodels` (ADF, KPSS, ACF/PACF, SARIMA/SARIMAX), `scipy`, `arch` / `statsmodels.tsa.regime_switching` (o optimización máxima verosimilitud personalizada para TVTP-MRS), `scikit-learn` (MI, escaladores, métricas).
- **Deep Learning & Fundacionales:** `torch` (PyTorch con `autograd` para regularización PINN y Pinball Loss), `chronos-forecasting` (`amazon/chronos-2`), `shap`.
- **Visualización:** `matplotlib`, `seaborn`.

### 8.3 Convención de trabajo paralelo en Git
- `main`: versión integrada y validada.
- `feat/persona-a-xm-saltos`: scripts de ingesta XM, EDA físico y extractor de saltos.
- `feat/persona-b-ext-modelos`: ingesta NOAA/DANE/combustibles, selección de variables por horizonte, motor *walk-forward* y modelos.

---

## 9. Referencias Bibliográficas Base

### De la propuesta oficial (`Degree_Project_Proposal.pdf`)
- Aksu, İ. Ö., Ghaemi, S., & Anvari-Moghaddam, A. (2026). A two-stage deep learning approach for accurate day-ahead electricity price forecasting. *Engineering Applications of Artificial Intelligence*, 163.
- Ben Amor, S., Boubaker, H., & Belkacem, L. (2018). Forecasting electricity spot price for Nord Pool market with a hybrid k-factor GARMA–LLWNN model. *Journal of Forecasting*, 37(8), 832–851.
- Bottieau, J., Wang, Y., De Grève, Z., Vallée, F., & Toubeau, J.-F. (2023). Interpretable transformer model for capturing regime switching effects of real-time electricity prices. *IEEE Transactions on Power Systems*, 38(3), 2162–2176.
- Cantillo-Luna, S., Moreno-Chuquen, R., & Lopez-Sotelo, J. (2024). Intra-day electricity price forecasting based on a Time2Vec-LSTM model. *CCIS*, Vol. 1865, pp. 107–121. Springer.
- Cartea, Á., & Figueroa, M. G. (2005). Pricing in electricity markets: A mean reverting jump diffusion model with seasonality. *Applied Mathematical Finance*, 12(4), 313–335.
- Chang, Z., Zhang, Y., & Chen, W. (2019). Electricity price prediction based on hybrid model of Adam optimized LSTM neural network and wavelet transform. *Energy*, 187, 115804.
- Chen, Z., Zhang, B., Du, C., Yang, C., & Gui, W. (2025). Outlier-adaptive-based non-crossing quantiles method for day-ahead electricity price forecasting. *Applied Energy*, 382, 125328.
- Ghimire, S., et al. (2025). Novel deep hybrid model for electricity price prediction based on dual decomposition. *Applied Energy*, 395.
- Herrera-Mejía, L., Hoyos, C. D., La Rotta, D., Mejía, Y., & Castillo, J. (2026). Forecasting day-ahead hydropower bids in the Colombian electricity market: A two-stage machine learning framework. *Smart Energy*, 21, 100221.
- Jia, H., et al. (2025). Forecasting electricity prices in the spot market utilizing wavelet packet decomposition integrated with a hybrid deep neural network. *Global Energy Interconnection*, 8(5), 874–890.
- Li, Y., et al. (2023). Dense skip attention based deep learning for day-ahead electricity price forecasting. *IEEE Transactions on Power Systems*, 38(5), 4308–4327.
- Lu, X., Qiu, J., Lei, G., & Zhu, J. (2024). An interval prediction method for day-ahead electricity price in wholesale market considering weather factors. *IEEE Transactions on Power Systems*, 39(2), 2558–2569.
- O'Connor, C., Bahloul, M., Rossi, R., Prestwich, S., & Visentin, A. (2025). Conformal prediction for electricity price forecasting in the day-ahead and real-time balancing market. *arXiv:2502.04935*.
- Poyrazoglu, G. (2019). Price estimation by random walk mean reversion in day-ahead electricity market. *IEEE PES ISGT-Europe*, pp. 1–5.
- Prabakaran, S., Paragiri, N. R., Noguera, G. R., & Gomez, F. A. (2020). Volatility modeling for EMCALI electricity prices. *ICPES*, pp. 432–438.
- Shao, Z., et al. (2021). A feature extraction- and ranking-based framework for electricity spot price forecasting using a hybrid deep neural network. *Electric Power Systems Research*, 200, 107453.
- Sun, W., & Wu, C. (2026). Research on energy futures hedging strategies for electricity retailers' risk based on monthly electricity price forecasting. *Energies*, 19(2), 552.
- Tahmasebifar, R., Sheikh-El-Eslami, M. K., & Kheirollahi, R. (2017). Point and interval forecasting of real-time and day-ahead electricity prices by a novel hybrid approach. *IET Generation, Transmission & Distribution*, 11(9), 2173–2183.
- Ugurlu, U., Tas, O., Kaya, A., & Oksuz, I. (2018). The financial effect of the electricity price forecasts' inaccuracy on a hydro-based generation company. *Energies*, 11(8).
- Velásquez, J. D., Dyner, I., & Franco, C. J. (2016). Modeling the effect of macroclimatic events on river inflows in the Colombian electricity market. *IEEE Latin America Transactions*, 14(10), 4287–4292.
- Xiong, H., & Mamon, R. (2019). A higher-order Markov chain-modulated model for electricity spot-price dynamics. *Applied Energy*, 233–234, 495–515.
- Yang, N., et al. (2025). A BiGRUSA-ResSE-KAN hybrid deep learning model for day-ahead electricity price prediction. *Symmetry*, 17(6).
- Yang, Z., Ce, L., & Lian, L. (2017). Electricity price forecasting by a hybrid model, combining wavelet transform, ARMA and kernel-based extreme learning machine methods. *Applied Energy*, 190, 291–305.

### Incorporaciones metodológicas integradas al diseño técnico
- Ansari, A. F., et al. / Amazon Science (2025). *Chronos-2: From Univariate to Universal Forecasting* (`amazon/chronos-2`, modelo fundacional *zero-shot* con soporte nativo de covariables mediante *Group Attention*).
- Filardo, A. J. (1994). Business-cycle phases and their transitional dynamics. *Journal of Business & Economic Statistics*, 12(3), 299–308. (Fundamento de *Time-Varying Transition Probability Markov Regime-Switching*, TVTP-MRS).
- Raissi, M., Perdikaris, P., & Karniadakis, G. E. (2019). Physics-informed neural networks: A deep learning framework for solving forward and inverse problems involving nonlinear partial differential equations. *Journal of Computational Physics*, 378, 686–707. (Inspiración para términos de regularización física diferenciable en la función de pérdida).
