from src.experiment import OUT, calibrate, empirical, experiment
from src.extension import extend, trace
from src.inference import analyze


def main():
    empirical()
    b = calibrate()
    runs = experiment(b)
    tests, _ = analyze(runs, OUT)
    columns = ["hypothesis", "effect", "ci_low", "ci_high", "p_holm", "reject"]
    print(tests[columns].to_string(index=False))
    extend(b, runs)
    trace(b)
    from src.figures import figures
    figures()


if __name__ == "__main__":
    main()

# Zhilin Andrew co-wrote this code with ChatGPT, which suggested ideas
# and hypotheses and implemented some of the functions.
