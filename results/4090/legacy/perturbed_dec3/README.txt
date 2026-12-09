Mixtral compute profile and HOBBIT-set decode run (suite e2) measured on 2026-12-03 while replay sweeps
were running on the same machine. Profile: 51.7 ms of compute per token (43.1 in the run before the
recollection), per-layer times summing to 1.40 times the unprofiled token time, prefill fit error 24%.
Decode run: the first repeat of three configurations is up to 6% slow, which fails the 3% criterion.
The decode run is not used. The profile has not been repeated on a quiet machine yet, so a copy of it is
still the Mixtral profile in the results directory (the "no stalls" row and the replay's compute constant).
