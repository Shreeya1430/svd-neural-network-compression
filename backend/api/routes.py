"""FastAPI routes connecting the React research website to PyTorch/SVD code."""

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import FileResponse

import config
from backend.models.schemas import CustomDigitRequest, ExperimentRequest, ExperimentResponse
from backend.services.svd_service import service

router = APIRouter(prefix="/api", tags=["SVD Compression API"])


@router.get("/health")
def health_check():
    return service.get_health()


@router.get("/config")
def get_config():
    return service.get_config_info()


@router.get("/architecture")
def get_architecture():
    return service.get_architecture()


@router.get("/samples")
def get_samples(count: int = Query(default=12, ge=1, le=24)):
    try:
        return service.get_mnist_samples(count=count)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.get("/singular-values")
def get_singular_values():
    try:
        return service.get_singular_value_spectra()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.get("/layer-matrix/{layer_name}")
def get_layer_matrix(
    layer_name: str,
    rows: int = Query(default=16, ge=4, le=32),
    cols: int = Query(default=24, ge=4, le=40),
):
    try:
        return service.get_layer_matrix_preview(layer_name=layer_name, rows=rows, cols=cols)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.get("/results")
def get_results():
    return service.get_results()


@router.get("/data-preparation")
def get_data_preparation():
    try:
        return service.get_data_preparation_info()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.get("/plots")
def list_plots():
    return service.list_plots()


@router.get("/plots/{filename}")
def get_plot_file(filename: str):
    if "/" in filename or "\\" in filename or ".." in filename:
        raise HTTPException(status_code=400, detail="Invalid plot filename.")
    target = (config.PLOTS_DIR / filename).resolve()
    if target.parent != config.PLOTS_DIR.resolve() or not target.exists():
        raise HTTPException(status_code=404, detail="Plot file not found.")
    return FileResponse(target, media_type="image/png")


@router.post("/experiments/run", response_model=ExperimentResponse)
def run_experiment(request: ExperimentRequest):
    try:
        return service.run_experiment(
            method=request.method,
            target_rank=request.target_rank,
            selected_layers=request.selected_layers,
            oversampling=request.oversampling,
            power_iterations=request.power_iterations,
            seed=request.seed,
            timing_repeats=request.timing_repeats,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.get("/mnist/explorer")
def mnist_explorer(
    digit: str = Query(default="all"),
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=20, ge=4, le=40),
    rank: int = Query(default=20, ge=1, le=64),
):
    try:
        digit_int = None if digit.lower() == "all" else int(digit)
        if digit_int is not None and not (0 <= digit_int <= 9):
            raise ValueError("digit must be 'all' or 0..9.")
        return service.get_mnist_explorer(
            digit=digit_int, page=page, page_size=page_size, rank=rank
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.post("/mnist/predict-custom")
def mnist_predict_custom(request: CustomDigitRequest):
    try:
        return service.predict_custom_digit(
            image_base64=request.image_base64,
            rank=request.rank,
            oversampling=request.oversampling,
            power_iterations=request.power_iterations,
            seed=request.seed,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.get("/mnist/evaluation")
def mnist_evaluation(
    rank: int = Query(default=20, ge=1, le=64),
    oversampling: int = Query(default=10, ge=0, le=32),
    power_iterations: int = Query(default=2, ge=0, le=10),
    seed: int = Query(default=42, ge=0, le=999999),
):
    try:
        return service.get_three_model_evaluation(
            rank=rank, oversampling=oversampling, power_iterations=power_iterations, seed=seed
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
