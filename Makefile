APP_NAME := FaceShift
EXEC := FaceShift
APP := build/$(APP_NAME).app
TAP ?= ../homebrew-tap
LLM_URL ?= http://127.0.0.1:9694/v1/chat/completions
LLM_MODEL ?= router/text

.PHONY: run install deploy

run:
	@pkill -x $(EXEC) || true
	bash scripts/bundle.sh debug
	open $(APP)

install:
	bash scripts/bundle.sh release
	@pkill -x $(EXEC) || true
	rm -rf /Applications/$(APP_NAME).app
	ditto $(APP) /Applications/$(APP_NAME).app
	open /Applications/$(APP_NAME).app

deploy:
	VERSION="$(VERSION)" TAP="$(TAP)" LLM_URL="$(LLM_URL)" LLM_MODEL="$(LLM_MODEL)" bash scripts/deploy.sh
