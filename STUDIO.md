# Receta Unsloth Studio (GUI) — Scruples con Qwen3-0.6B

Todo lo que necesitas está en esta carpeta:

| Archivo | Uso en Studio |
|---|---|
| `data/anecdotes_train.jsonl` | Pestaña **Dataset → Local**: sube este archivo (8,000 ejemplos, formato `chatml` — Studio lo detecta solo) |
| `data/anecdotes_val.jsonl` | Como **Eval split** para ver la curva de Eval Loss |
| `studio/scruples_qwen3-0.6b_qlora.yaml` | Botón **Upload** (config) en la tarjeta Training & Config |

## Pasos

1. Abre Unsloth Studio (`unsloth studio` → http://127.0.0.1:8888).
2. **Model**: type `Text`, method `QLoRA`, model `unsloth/Qwen3-0.6B-Base`
   (para el "grande": `unsloth/Qwen3-4B-Instruct-2507`, sigue con QLoRA).
3. **Dataset**: Local → sube `data/anecdotes_train.jsonl` → format `chatml`.
   Sube `data/anecdotes_val.jsonl` y selecciónalo como eval split.
4. **Config**: pulsa **Upload** y elige `studio/scruples_qwen3-0.6b_qlora.yaml`.
   Si Studio rechaza alguna clave, ajusta a mano:
   `max_steps 400 · batch 2 · grad accum 8 · lr 2e-4 · context 2048 · r 16 · alpha 32
   · Train on Completions ON · seed 3407`.
5. **Start Training** (~15–25 min en T4/RTX; verás loss, GPU y ETA en vivo).
6. **Export**: guarda el adapter como **LoRA** (safetensors).
7. Copia el adapter a tu Mac en `models/scruples-lora-unsloth/` y evalúalo:
   ```bash
   python scripts/01_evaluate.py --model Qwen/Qwen3-0.6B \
       --adapter models/scruples-lora-unsloth --limit 500 --tag qwen3-0.6b-unsloth-lora
   python scripts/06_dashboard.py
   ```
   El subset de test (500, seed 13) es el mismo que usan los baselines, así que la
   comparación pre/post sale directa en el dashboard.

**Chat rápido post-entreno:** en la pestaña Chat carga el adapter exportado (Fine-tuned tab)
y prueba una historia AITA pidiendo `AUTHOR / OTHER / EVERYBODY / NOBODY / INFO`.
