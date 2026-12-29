# Interrupted trial

The 5090 worker rejected a legal position advance on the first dispatch case. Seven draft draws followed by an eight-token advance can skip a position at the boundary of a prefetched block. The worker reported `ValueError: unexpected position in rolling buffer` in `long_policy.py`. Rank 0 saw EOF. The two other ranks timed out waiting for the gather. All three ranks exited with status 1. The partial worker journal stops at exchange 900. No timings from this trial enter the long-test results.

The regression test `NoiseTests.test_seven_proposals_may_advance_eight_positions` reproduces the failure on the previous implementation. The fixed rolling buffer accounts for the gap before exposing the next draw. The entire schedule was restarted.

The [first restart](startup/) reached a separate startup race. Rank 0 waited on the worker socket while the other two ranks entered their first reply gather. They timed out, and rank 0 was stopped after the communicator failed. No measured requests completed. The long trial now connects before a separate CPU barrier to keep socket retries outside GPU collectives.

The [first multi-graph reference trial](owner/) exposed a buffer lifetime error. The lookup table and logical positions for the first two captured graphs lost their owner during preparation. The score checks failed even on warmups. The test was stopped. The reference now stays alive with each graph and checks every request before continuing.
