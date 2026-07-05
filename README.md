# Difusión vs Flow Matching en 2D — visualizador educativo

Comparación visual de **modelos generativos score-based (difusión)** y **Flow Matching**
sobre distribuciones sintéticas 2D. Todo se controla por configuración desde un único
punto de entrada (`main.py`): entrenar, generar muestras y regenerar las 8 animaciones.

## Contenido

- **Distribuciones 2D**: `two_moons`, `eight_gaussians`, `checkerboard`, `spirals`,
  `concentric_rings`, `pinwheel`, `anisotropic_gaussians` (escala espacial común).
- **Procesos forward (SDE)**: VP, VE y sub-VP, con perturbation kernel en forma cerrada.
- **Modelos** (MLP + embedding temporal sinusoidal): ε-prediction, v-prediction y
  Flow Matching (campo de velocidad, path lineal `x_t = (1−t)x₀ + t·x₁`).
- **Samplers**: reverse-time SDE, Probability Flow ODE y ODE de Flow Matching.
- **Integradores**: Euler, Euler–Maruyama y Heun (2º orden).
- **Conversiones** score ↔ ε ↔ v (`src/models/parametrizations.py`), verificadas con
  tests analíticos, para reutilizar un mismo modelo en distintos samplers.

## Instalación

Requiere Python 3.10+ y `ffmpeg` en el PATH (para `.mp4`; sin él cae a `.gif`).

```bash
pip install -r requirements.txt
```

## Uso

### Entrenar

```bash
python main.py train --config configs/vp_eps.yaml          # difusión VP, ε-prediction
python main.py train --config configs/vp_vprediction.yaml  # difusión VP, v-prediction
python main.py train --config configs/flow_matching.yaml   # flow matching
```

Los checkpoints (últimos y `_best`, con EMA) se guardan en `checkpoints/` junto a la
config exacta usada (`.yaml`). Entrenan en CPU en pocos minutos.

### Generar muestras

```bash
python main.py generate --config configs/vp_eps.yaml --sampler pf_ode --steps 100
python main.py generate --config configs/vp_eps.yaml --sampler reverse_sde --integrator euler_maruyama --steps 500
python main.py generate --config configs/flow_matching.yaml --sampler flow_ode --steps 50
```

Guarda figura (`.png`), tensor de muestras (`.pt`) y config usada en `outputs/samples/`.

### Animaciones

```bash
python main.py animate --config configs/default.yaml --animation all
python main.py animate --config configs/animations/score_field.yaml --animation score_field
```

Las 8 animaciones (en `outputs/animations/`, cada una con su `.config.yaml`):

| #   | Nombre                 | Contenido                                                                  |
| --- | ---------------------- | -------------------------------------------------------------------------- |
| 1   | `forward_comparison`   | VP / VE / sub-VP sincronizados: mismas muestras, escala y tiempos          |
| 2   | `density_evolution`    | Densidad 2D durante el forward para dos distribuciones                     |
| 3   | `forward_trajectories` | Trayectorias forward acumuladas (Euler–Maruyama)                           |
| 4   | `score_field`          | Campo de score aprendido para distintos t + partículas x_t                 |
| 5   | `reverse_sde`          | Generación ruido → objetivo con trayectorias acumuladas                    |
| 6   | `pf_ode`               | PF-ODE determinista, mismas semillas y t-grid que la reverse-SDE           |
| 7   | `flow_matching`        | Transporte base → objetivo: partículas + trayectorias + campo de velocidad |
| 8   | `steps_effect`         | Efecto de N ∈ {10, 25, 50, 100, 250} en PF-ODE y Flow Matching             |

### Overrides por CLI

```bash
python main.py train --config configs/vp_eps.yaml --distribution eight_gaussians --sde subvp --seed 7
python main.py generate --config configs/vp_eps.yaml --sampler pf_ode --integrator euler --steps 25
```

Flags: `--distribution`, `--model {eps_pred,v_pred,flow_matching}`, `--sde {vp,ve,subvp}`,
`--sampler {reverse_sde,pf_ode,flow_ode}`, `--integrator {euler,euler_maruyama,heun}`,
`--steps N`, `--seed S`, `--device`, `--n-samples`.

Combinaciones coherentes: `reverse_sde` ⇒ `euler_maruyama`; `pf_ode` y `flow_ode` ⇒
`euler` o `heun` (se valida en `src/sampling/integrators.py`).

## Reproducibilidad

- `src/utils/seed.py` fija `random`, `numpy` y `torch`; las animaciones y samplers usan
  además `torch.Generator` con semillas derivadas de `seed`.
- Reverse-SDE y PF-ODE parten de **las mismas semillas iniciales** y usan el **mismo
  t-grid**, para una comparación justa (animaciones 5 y 6).
- Cada video/checkpoint/figura guarda junto a sí la config exacta usada.
- Fuente de no-determinismo conocida: kernels CUDA no deterministas; en CPU (default)
  los resultados son deterministas.

## Estructura

```
main.py                 # CLI: train / generate / animate
configs/                # configs YAML (+ configs/animations/ por animación)
src/config.py           # dataclasses + carga/validación + overrides
src/data/distributions.py
src/sde/                # base (f, g, marginal_prob, prior), vp, ve, subvp
src/models/             # MLP temporal + conversiones score/ε/v y target FM
src/training/           # losses (DSM ε/v, FM) + trainer con EMA y checkpoints
src/sampling/           # integradores + reverse_sde / pf_ode / flow_ode
src/viz/                # animators (8), fields (grillas), rendering (ffmpeg/GIF)
tests/                  # shapes, conversiones analíticas, marginales del SDE
```

## Tests

```bash
python -m pytest tests -q
```

Cubren: catálogo de distribuciones (shapes, semillas, escala común), marginales de los
tres SDEs contra simulación Euler–Maruyama, conversiones ε↔v↔score analíticas,
integradores (orden de Heun) y shapes/combinaciones de los samplers.

## Reproducir todo desde cero

```bash
pip install -r requirements.txt
python -m pytest tests -q
python main.py train --config configs/vp_eps.yaml
python main.py train --config configs/vp_vprediction.yaml
python main.py train --config configs/flow_matching.yaml
python main.py animate --config configs/default.yaml --animation all
```
