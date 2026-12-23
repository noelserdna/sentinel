<p align="center"><img src="assets/banner.jpg" alt="A violet watchtower whose lime searchlight holds back a stream of coins escaping between vaults" width="100%">
  <br><img src="assets/banner.svg" alt="Sentinel: modelos diminutos que montan guardia sobre bóvedas y pools, dentro del ledger" width="100%"></p>

<p align="center">
  <img alt="Licencia: Apache-2.0" src="https://img.shields.io/badge/licencia-Apache--2.0-C8F03C?style=flat-square&labelColor=2A1846">
  <img alt="Scrypto 1.4.0" src="https://img.shields.io/badge/Scrypto-1.4.0-C8F03C?style=flat-square&labelColor=2A1846">
  <img alt="Rust 1.92" src="https://img.shields.io/badge/Rust-1.92-C8F03C?style=flat-square&labelColor=2A1846">
  <img alt="Solo enteros, no_std" src="https://img.shields.io/badge/inferencia-solo%20enteros%2C%20no__std-C8F03C?style=flat-square&labelColor=2A1846">
  <img alt="Red: Stokenet" src="https://img.shields.io/badge/red-solo%20Stokenet-9A8CC6?style=flat-square&labelColor=2A1846">
  <img alt="Estado: investigación" src="https://img.shields.io/badge/estado-investigaci%C3%B3n%2C%20sin%20auditar-9A8CC6?style=flat-square&labelColor=2A1846">
</p>

<p align="center"><a href="README.md">English</a> · <b>Español</b></p>

# Sentinel

**Modelos diminutos que montan guardia sobre bóvedas y pools, dentro del ledger.**

Sentinel es un conjunto de blueprints de Scrypto y una biblioteca de Rust, solo con enteros, que meten modelos de
decisión pequeños *dentro* de un contrato de Radix:

- **`GuardedVault`** puntúa cada retirada y **retiene** las sospechosas durante un tiempo, en vez de rechazarlas. Un
  guardián puede cancelar una retirada retenida antes de que se libere.
- **`DynamicPoolV2`** fija la comisión de cada swap con una previsión de la volatilidad del pool en la próxima hora.
- **`ModelRegistry`** publica modelos por su hash para que otros contratos los llamen, con un royalty nativo por
  llamada.

Todas las puntuaciones se calculan con enteros. Los mismos bytes dan la misma puntuación en Python, en nativo y en el
motor de Radix. Este informe cuenta lo que las guardias paran y, con el mismo peso, lo que no paran.

> **Estado.** Es código de investigación, desplegado solo en Stokenet y sin auditar. No lo uses en mainnet para
> proteger fondos reales.

---

## Por qué

En diciembre de 2026 se vaciaron dos DEX de Radix: DeXian y AlphaDEX, este último sin causa publicada. En un vaciado
así lo que más falta hace es **tiempo**: alguien tiene que darse cuenta, y el atacante no debe llevárselo todo en una
transacción.

Un clasificador que **rechaza** retiradas es un mal trato: cada falsa alarma deja a un usuario legítimo sin acceso a
sus propios fondos. Sentinel adopta la postura contraria:

- **Retener, no rechazar.** La retirada marcada pasa a una bóveda aparte y quien la pidió recibe un ticket. Los fondos
  se liberan pasados `hold_secs`, salvo que el guardián la cancele antes.
- Una falsa alarma cuesta un **retraso**. Un acierto para un vaciado **antes de que termine**.
- El modelo es **una barandilla, no la única llave.** Va junto a una regla simple y a una guardia acumulada, nunca
  solo.

El pool aplica la misma idea al precio. Los proveedores de liquidez pierden más con el arbitraje cuando el precio está
a punto de moverse, así que la comisión debería subir *antes* del movimiento. La pregunta es si un modelo diminuto lo
prevé mejor que la regla clásica (la volatilidad de la última hora).

## Cómo funciona

### La bóveda: tres guardias, una retención

```mermaid
flowchart LR
    W([retirar participaciones]) --> F["Estadísticas de flujo<br/>24 cubetas horarias y medias móviles<br/>(se actualizan en cada depósito y retirada)"]
    F --> R{"Regla<br/>importe / saldo<br/>> frac_limit?"}
    F --> M{"Modelo<br/>TM01 16+16, 8 variables<br/>puntuación > umbral?"}
    F --> D{"Caída<br/>desde el máximo horario<br/>de 24 h > límite?"}
    R -- alguna sí --> H["RETENER<br/>fondos a una bóveda aparte<br/>ticket para quien retira"]
    M -- alguna sí --> H
    D -- alguna sí --> H
    R -- ninguna --> P([se paga al momento])
    M -- ninguna --> P
    D -- ninguna --> P
    H --> C{"antes de hold_secs:<br/>¿cancela el guardián?"}
    C -- sí --> B([los fondos vuelven a la bóveda])
    C -- no --> CL([se reclama pasado hold_secs])
```

- **Regla:** una sola retirada mayor que una parte del saldo (el modelo entrenado usa ~24 %).
- **Modelo:** una red entera 16+16 (663 bytes, 400 multiplicaciones) lee ocho variables en log2 Q8 que el propio
  contrato mantiene: fracción del saldo, tamaño frente a la retirada típica, salidas de la última hora y del último
  día, ritmo, tiempo desde la retirada anterior, neto de la hora y antigüedad.
- **Caída:** el saldo no puede caer más de `drain_limit_ppm` por debajo de su máximo horario de las últimas 24 h. El
  saldo de cada hora se reconstruye con las cubetas de flujo que la bóveda ya tiene. Un depósito relámpago no amplía
  el límite, y los depósitos hechos dentro de la ventana también quedan protegidos.
- Los umbrales se calibran **por bóveda**, con su propio historial.

### El pool: comisión según la volatilidad prevista

```mermaid
flowchart LR
    S([swap]) --> X["Estadísticas DexFlow2<br/>volatilidad que se desvanece (10 min, 6 h),<br/>volatilidad de 1 h y 24 h,<br/>flujo e imbalance ponderados por volumen, sentido"]
    X --> E{"origen del modelo"}
    E -- incorporado --> M1["TM01 16+16<br/>en el KV store del pool"]
    E -- por model_id --> REG["ModelRegistry.score<br/>(+ royalty por llamada)"]
    M1 --> SC["puntuación: volatilidad de la próxima hora"]
    REG --> SC
    SC --> FEE["comisión = interpolar(puntuación;<br/>fee_min_ppm … fee_max_ppm)"]
    FEE --> OUT([swap de producto constante<br/>la comisión queda para los LP])
```

Ninguna variable de la v2 depende del tamaño de la operación que se cotiza ni del número de swaps. Las volatilidades
se desvanecen con el tiempo y los flujos se ponderan por volumen.

## Resultados y límites

Todos los datos salen de mainnet de Radix, en solo lectura, a través del Gateway público. Los límites van al lado de
los resultados a los que matizan, no en una nota al pie.

### Coste en la cadena y exactitud

| | Resultado |
|---|---|
| Modelo 16+16 en una retirada | ~16 k unidades de ejecución de ~7,0 M; una retirada normal cuesta **~0,51 XRD** en Stokenet |
| TM01 más grande (128+128+128, 33.920 multiplicaciones) | ~1 M de unidades, el **1 %** de una transacción |
| TM02 más grande (int8 troceado por filas) | ~**4,3 M de pesos** por transacción (71,8 M de unidades) |
| Exactitud bit a bit | Python = nativo en 5.000/5.000 filas por modelo; simulador = nativo en 9/9 retiradas; pool en Stokenet **20/20** swaps |
| Swap con el modelo incorporado frente a por el registro | 0,476 XRD frente a 0,618 XRD en Stokenet (+1,84 M de unidades por llamada, royalty de 0,05 XRD) |

Llamar a otro contrato cuesta ~620 k unidades más ~6,25 k por KB del WASM llamado, en cada llamada. Son unas 60 veces
el modelo, así que el registro compensa cuando el modelo es caro de mantener o de actualizar, no para ahorrar cálculo.

### Cortafuegos: ataques reales (cada incidente fuera por turnos)

Datos: 104 componentes, 1,86 M de movimientos, 7 incidentes de 2026, 48 componentes víctima con historial suficiente y
10.318 ataques sintéticos (golpe único, ráfaga y vaciado lento). El umbral de cada bóveda se fija para ~1 % de falsas
alarmas.

| Detector | Ataques reales | Sintéticos | Falsas alarmas |
|---|---|---|---|
| Regla `frac_tvl` (retirada / saldo) | 39/48 | 5.552 | 2,29 % |
| Red 16+16 | 23/48 | 7.995 | 1,41 % |
| Red 128+128 | 27/48 | 8.079 | 1,41 % |
| **Red 16+16 o regla** | **41/48** | **8.091** | 2,14 % |
| Red 128+128 o regla | 42/48 | 8.039 | 2,08 % |

| Límite | Qué significa |
|---|---|
| **30 de las 48 víctimas son de HYP_coll**, una quema a nivel de recurso fuera del modelo de amenaza | El 41-42/48 se apoya sobre todo en un incidente que no corresponde a una guardia de bóveda. Sin HYP_coll (18 víctimas de 5 incidentes, todos los detectores a ≤ 1 % de falsas alarmas), la regla caza **12**, el mejor GBDT o la red 64+64 10, la red 16+16 **6**, y ningún modelo es significativamente mejor (Holm). |
| **Ninguna red sola alcanza a la regla** | Curva de escala de 400 a 16,8 M de pesos: en float la curva es plana (27-32/48 ataques reales). El límite no es el tamaño, son los datos. |
| Regla y red se compararon con falsas alarmas distintas | 2,29 % frente a ~1,0-1,4 %. Falta una tabla con las falsas alarmas igualadas. |
| Qué aporta la red | ~45 % más de ataques sintéticos (vaciados lentos y por ráfagas) y casos que la regla no ve (DeXian, Weft de diciembre). |
| Bóvedas nuevas | En Stokenet, una bóveda v1 de pocos minutos y con umbral global **no** vio un vaciado gradual. De ahí la calibración por bóveda y la guardia de caída. |

### Cortafuegos: un atacante que conoce los pesos

Pesos, variables y estado son públicos: el atacante puede simular en local antes de actuar. Simulación desde 1.357
estados reales de bóvedas de mainnet (80 componentes): tiempo para vaciar el 90 % con cada guardia.

| Guardia | Vaciar el 50 % (mediana) | Vaciar el 90 % (mediana) | Falsas alarmas |
|---|---|---|---|
| Ninguna | 1 s | 1 s | — |
| Regla | 3 s | 10 s | 0,99 % |
| Modelo 16+16 | 4 s | 37 s | 0,76 % |
| Regla o modelo | 9 s | 76 s | 1,63 % |
| **Regla + modelo + caída (v2)** | 19 s | **2,0 días** [IC 25,6 h – 3,0 d] | **4,65 %** |

- **Los clasificadores por retirada se esquivan.** Quien conoce los pesos parte el vaciado en retiradas que pasan una
  a una, sea cual sea el tamaño del modelo. Solo le frenan las guardias acumuladas.
- **Una ráfaga en el mismo segundo** (≤ 64 retiradas en un manifiesto o desde varias cuentas) vacía en **1 s** las
  guardias por retirada: t90 pasa de 76 s a 1 s, y basta 1 s en el 62 % de los estados. Un depósito relámpago rompe el
  modelo solo. Donde las guardias acumuladas frenan, el mejor atacante encontrado no gana nada: aceleración 1,00
  [1,00 – 1,01].
- **Los 2,0 días son un escalón, no una cifra fina.** Las medianas van en saltos de una ventana de 24 h, así que la
  lectura honesta es «entre 1 y 3 días».
- **La guardia solo da tiempo para lo que queda por encima del límite.** Los límites calibrados salen altos: un 68 %
  al día en la mediana (p25 36 %, p75 98 %), porque el tráfico normal de mainnet mueve mucho en un día. En cerca de la
  mitad de los estados (53-55 %) el atacante se lleva el 50 % en menos de un minuto.
- La guardia de caída ve máximos por hora, así que en la primera hora de una bóveda no ve nada.
- Scrypto no da la identidad de quien llama: «cuenta nueva» o el camino de llamadas no pueden ser variables sin
  insignias.

### Comisión dinámica: prever la volatilidad de la próxima hora

991 k swaps de 22 pools de mainnet, dos pliegues por pool (cada modelo se prueba con pools que no ha visto).

| Predictor | R² |
|---|---|
| Regla: volatilidad de la última hora | 0,353 |
| Lineal (variables v2) | 0,477 |
| **Red 16+16, v2** | **0,507** (validación cruzada); 0,552 el modelo final |
| Red 16+16, v1 | 0,509 |

La v2 resiste las manipulaciones que rompían la v1:

| Ataque | Modelo v1 | Modelo v2 | Regla |
|---|---|---|---|
| Partir 10× la operación típica: comisión mediana, sola → mejor partición | 6.848 → 2.390 ppm | 4.365 → 2.557 | 6.069 → 3.816 |
| … estados donde partir ahorra > 20 % | 95 % | 68 % | 58 % |
| Pools en XRD donde el polvo compensa | 261 de 500 | **26 de 500** | — |
| Idas y vueltas para subir la comisión de otro | 4.905 → 8.095 | 4.365 → 7.933 | 6.069 → 8.927 |

| Límite | Qué significa |
|---|---|
| El R² de 0,51-0,55 frente a 0,35 habla del **nivel**, no del momento | Dentro de un pool, decidir *cuándo* subir la comisión es un empate: correlación de rangos mediana por pool 0,58 frente a 0,59 de la regla. |
| **Ninguna comisión dinámica gana a una comisión fija calibrada por pool** | En una reevaluación con una sola definición de precio (marginal tras el swap, sin comisión), en 30 combinaciones la ganancia mediana por pool es de 0,00 pb. R² con pools no vistos en esa prueba: volatilidad de 10 min 0,530, HAR 0,609, lineal 0,628, red 0,636, GBDT 0,638. |
| La v2 desplegada usa el precio de ejecución, que incluye su propia comisión dinámica | Eso crea un bucle comisión → volatilidad → comisión cuyo tamaño no se ha medido. El entrenamiento usó el precio de ejecución con comisión fija. |
| Partir sigue ahorrando, por el momento elegido | Repartir los trozos en el tiempo y esperar a que baje la volatilidad funciona contra el modelo igual que contra la regla. |
| Las idas y vueltas siguen subiendo la comisión de otros | Es propio de cualquier comisión por volatilidad. |

### Más allá de bóvedas y pools: liquidaciones

El mismo método se probó con el riesgo de liquidación (Aave v2/v3, Spark y Weft con el factor de salud exacto) y un
contrato de préstamo consumidor. **Clasificando, el modelo gana** (+0,085 [+0,037; +0,107] en posiciones reales).
**Como política, con la misma deuda permitida, no gana a la regla** ln(HF) / volatilidad, y la ganancia viene de las
variables, no de la no linealidad: una regresión logística con las mismas variables empata. Ese contrato no forma parte
de este repositorio.

**Conclusión.** Los modelos diminutos de este repositorio son exactos, baratos y verificables, pero en estas tareas
ninguno gana a una regla bien elegida. Lo que protege la bóveda es la guardia acumulada, y el modelo es una barandilla
más a su lado.

## Arranque rápido

Requisitos: Rust 1.92 con el target `wasm32-unknown-unknown` (lo fija `rust-toolchain.toml`) y un compilador de C.
Para entrenar, Python 3 con NumPy.

```bash
git clone <este repositorio> sentinel && cd sentinel

# biblioteca de inferencia entera (TM01 / TM02 / TM03, variables de flujo y de DEX)
cargo test --release --manifest-path crates/tinymodel/Cargo.toml

# blueprints en el simulador de Scrypto (1.4.0); la primera compilación tarda
(cd blueprints/guarded-vault   && cargo test --release)
(cd blueprints/dynamic-pool-v2 && cargo test --release)   # también publica ../model-registry

# herramienta de datos: los modelos incluidos puntúan 5.000 filas de mainnet cada uno igual que Python
cargo test --release --manifest-path tools/guard-data/Cargo.toml

# identidad de los modelos (Blake2b-256 de los bytes)
b2sum -l 256 models/*.tm01
```

`model_id` esperados:

| Modelo | Fichero | `model_id` |
|---|---|---|
| Cortafuegos 16+16 (umbral 8.836, regla −532) | `models/guard.tm01` | `88971477072fc3cab6f6f8402924f6d3e86d8c8823fc91ba7917152546dece2f` |
| DEX v2 16+16 | `models/dex2.tm01` | `384f40618327651207365e73a054c04bfaba4c50c69bc3ec7c584bcf83087829` |

Para descargar los datos y reentrenar, ver [`docs/REPRODUCE.md`](docs/REPRODUCE.md) (en inglés).

## Mapa del repositorio

| Ruta | Qué hay |
|---|---|
| `crates/tinymodel` | Inferencia `no_std` solo con enteros: TM01 (MLP pequeña), TM02 (troceada por filas, más grande), TM03 (ensembles de árboles, [especificación](crates/tinymodel/TM03.md)); `flow` (variables de bóveda, caída), `dex` (variables de pool v1/v2) |
| `blueprints/guarded-vault` | `GuardedVault` v2: regla + modelo + caída, retención y reclamo, cancelación del guardián |
| `blueprints/dynamic-pool-v2` | `DynamicPoolV2`: pool de producto constante con la comisión del modelo (incorporado o por el registro) |
| `blueprints/model-registry` | `ModelRegistry`: modelos por `model_id`, `score` con royalty nativo por llamada |
| `tools/guard-data` | Descarga del Gateway en solo lectura, variables (el mismo código que el contrato), puntuación nativa, banco del atacante |
| `tools/py` | Entrenamiento, cuantización, barrido con cada incidente fuera, límites por bóveda, informes de ataque e IC por bootstrap |
| `models/` | Los dos modelos entrenados, sus metadatos y 5.000 filas de verificación de cada uno |
| `data/lists/` | Componentes (pools normales y víctimas) y transacciones de ataque: identificadores públicos del ledger |

No se incluyen los datos brutos (un script los descarga), el pool v1, los scripts de despliegue ni los estudios que
necesitaron cuadernos con GPU. [`docs/REPRODUCE.md`](docs/REPRODUCE.md) dice cuáles y por qué.

## Desplegado en Stokenet

Direcciones públicas de componente en la red de pruebas de Radix. Solo para inspeccionarlas: sin valor ni garantías.

| Componente | Dirección |
|---|---|
| `GuardedVault` v2 (retención de 180 s, caída máxima del 25 %) | `component_tdx_2_1czc3lvuydgymfhh7w3ul87lg4fkm2fs7yfz030sc4w50zcdwcgxwe7` |
| `DynamicPoolV2` (modelo por el registro) | `component_tdx_2_1czff0ktgr7204xmdml0kqy54npp9y29dj3pnqescuw0mdjeu7wkzuy` |
| `ModelRegistry` (royalty de 0,05 XRD por `score`) | `component_tdx_2_1cz48686j5yv8vp5rlfjjgkvthmzsjk55j2nl8cdtrxcp78fd0spwag` |
| `GuardedVault` v1 (sin guardia de caída; histórico) | `component_tdx_2_1cz5kztrp59hml8ez22e8r3ldhde86astqpfrqezhhxzlcefp3muujc` |

En la bóveda v2, un vaciado gradual de 6 × 260 participaciones cada 20 s se retuvo en la primera retirada por el
modelo. La segunda y la tercera pasaron, y desde la cuarta la guardia de caída las retuvo todas (caída del 26,9 %).
Una retirada normal sigue costando 0,510 XRD.

## Por qué «Sentinel»

Un centinela no dispara a quien se acerca. Lo detiene en la puerta, da la alarma y espera a que decida alguien con
autoridad. Ese es todo el diseño: retener, avisar al guardián y liberar a su hora. Un centinela también informa de lo
que no pudo ver, y este README también.

## Licencia

Apache-2.0. Ver [`LICENSE`](LICENSE). Los datos de `data/` y `models/` derivan de datos públicos del ledger de Radix.
