install:
	pip install -r requirements.txt
	npm install
test:
	pytest -q
demo:
	python demo.py
run:
	uvicorn app:create_app --factory --port 8000
