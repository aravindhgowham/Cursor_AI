IMAGE?=horn-classifier:cpu
DATA?=$(PWD)/DATA
ARTIFACTS?=$(PWD)/artifacts
SAMPLE_RATE?=16000
DURATION?=4.0

.PHONY: docker-build
 docker-build:
	docker build -t $(IMAGE) .

.PHONY: dummy-data
 dummy-data:
	mkdir -p $(DATA)
	docker run --rm -v $(DATA):/data $(IMAGE) \
		python -m scripts.generate_dummy_data --out_dir /data --sample_rate $(SAMPLE_RATE) --duration_sec $(DURATION) --num_per_class 50

.PHONY: train
 train:
	mkdir -p $(ARTIFACTS)
	docker run --rm -v $(DATA):/data -v $(ARTIFACTS):/app/artifacts $(IMAGE) \
		python -m horn_classifier.train --data_dir /data --epochs 5 --batch_size 32 --lr 1e-3 --sample_rate $(SAMPLE_RATE) --duration_sec $(DURATION) --num_workers 4

.PHONY: infer
 infer:
	docker run --rm -v $(ARTIFACTS):/app/artifacts -v $(DATA):/data $(IMAGE) \
		python -m horn_classifier.infer --checkpoint artifacts/best_model.pt --audio_dir /data --sample_rate $(SAMPLE_RATE) --duration_sec $(DURATION)