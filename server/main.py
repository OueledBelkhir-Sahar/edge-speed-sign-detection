from fastapi import FastAPI

app = FastAPI(title="Speed Sign Detection API", version="0.1.0")


@app.get("/")
def read_root():
    return {"message": "Speed Sign Detection API - see /docs"}