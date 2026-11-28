# Third-party engine

Calibration needs [settlers_of_catan_rl](https://github.com/TSVRN9/settlers_of_catan_rl) (Rust `catan_engine` + `v89w.bin`).

It is **not** committed here (nested clone). Fetch once locally:

```powershell
git clone https://github.com/TSVRN9/settlers_of_catan_rl.git third_party/settlers_of_catan_rl
cd third_party/settlers_of_catan_rl
git checkout 19c8ca4c27238aad1df2580c7daa0c4478aa2006
```

GitHub Actions clones the same pin automatically (see `.github/workflows/calibrate.yml`).
