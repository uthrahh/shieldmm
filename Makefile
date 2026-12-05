# One-command execution:  make run      (or: docker build -t shieldmm . && docker run --rm shieldmm)
PY ?= python3
export PYTHONPATH := src

.PHONY: run test bench bench-full arena redteam sensitivity exploit validate explain docker

run:            ## end-to-end sample evaluation on held-out seeds (< 3 min), writes results/report_quick.html
	$(PY) -m yubi_mm run

test:           ## unit + invariant + fuzz + adversarial regression suites
	$(PY) -m pytest

bench:          ## matching-engine micro-benchmark
	$(PY) -m yubi_mm bench

redteam:        ## momentum ignition: hand-designed attack and the optimiser's worst find
	$(PY) -m yubi_mm redteam --seeds 30 --tag full

arena:          ## head-to-head: all agents trade in ONE shared book (+ ShieldMM variants swapped in)
	$(PY) -m yubi_mm arena --seeds 30 --tag full --ablations

exploit:        ## a competitor's optimiser: worst outside order flow vs ShieldMM, and does it pay?
	$(PY) -m yubi_mm exploit --candidates 60 --seeds 30 --tag full

validate:       ## model risk: which stylized facts of real markets the simulator reproduces, which not
	$(PY) -m yubi_mm validate --tag full

sensitivity:    ## every tuned parameter x0.5 / x1.5 on held-out seeds: plateau or knife-edge?
	$(PY) -m yubi_mm sensitivity --seeds 30 --tag full

bench-full:     ## regenerate every number in SUBMISSION.md (results/*_full.*); tests/test_claims.py checks them
	$(PY) -m yubi_mm evaluate --seeds 30 --ablations --tag full
	$(PY) -m yubi_mm arena --seeds 30 --tag full --ablations
	$(PY) -m yubi_mm redteam --seeds 30 --tag full
	$(PY) -m yubi_mm exploit --candidates 60 --seeds 30 --tag full
	$(PY) -m yubi_mm sensitivity --seeds 30 --tag full
	$(PY) -m yubi_mm validate --tag full
	$(PY) -m yubi_mm bench --tag full
	$(PY) -m yubi_mm report --tag full

explain:        ## why did the agent quote that? (news jump, step 218)
	$(PY) -m yubi_mm explain

docker:
	docker build -t shieldmm . && docker run --rm shieldmm
