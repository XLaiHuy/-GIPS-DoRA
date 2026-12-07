# Layer-Wise GIPS Geometry Proof (`Qwen/Qwen2.5-3B`, rank=32, centered=False)

| Layer Input | Role | Seen Mean Gain | Unseen Mean Gain | Mean Pairwise PA Reduction |
| :--- | :--- | :---: | :---: | :---: |
| `hidden_states[32]` | Backbone Layer 32 input | **37.30x** | **35.12x** | **+59.723°** |
| `hidden_states[33]` | Backbone Layer 33 input | **35.27x** | **32.79x** | **+57.893°** |
| `hidden_states[34]` | Backbone Layer 34 input | **33.67x** | **30.88x** | **+58.121°** |
| `hidden_states[35]` | Backbone Layer 35 input | **33.62x** | **30.99x** | **+57.939°** |
| `hidden_states[36]` | Detector Head (`last_hidden_state`) | **40.80x** | **38.27x** | **+59.690°** |
