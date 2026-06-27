// chess_round_food_timer.cpp
//
// "Do I have time to get food before the next round starts?"
//
// A Swiss round ends when the LAST game finishes, so predicting the round end is
// predicting a maximum. The games still running are right-CENSORED (we only know
// each has lasted longer than the current elapsed time) and they carry the tail
// information -- the long grinds are exactly the games not yet done. Fitting only
// to finished games makes the predictor dangerously optimistic.
//
// Model:  game duration ~ shifted log-normal, fit by MAP with right-censoring.
//         round end      = max over the running games of their (censored) finish times.
//         decision       = plan against the EARLIEST plausible start (a low quantile),
//                          and report P(round starts before you are back).
//
// Build:  g++ -std=c++17 -O2 chess_round_food_timer.cpp -o timer && ./timer
//
// Standard library only.

#include <iostream>
#include <iomanip>
#include <vector>
#include <string>
#include <algorithm>
#include <numeric>
#include <cmath>
#include <cstdio>
#include <limits>

namespace {

constexpr double INV_SQRT2 = 0.70710678118654752440;
constexpr double LOG_2PI   = 1.83787706640934548356; // ln(2*pi)
constexpr double NEG_INF   = -std::numeric_limits<double>::infinity();

// ----------------------------- stats helpers ------------------------------- //

double normalCdf(double z) { return 0.5 * std::erfc(-z * INV_SQRT2); }

// Survival function, written this way to stay accurate deep in the tail.
double normalSf(double z)  { return 0.5 * std::erfc(z * INV_SQRT2); }

// Log-normal on a duration y > 0: ln(y) ~ Normal(mu, sigma).
double lognormalLogPdf(double y, double mu, double sigma) {
    if (y <= 0.0) return NEG_INF;
    const double z = (std::log(y) - mu) / sigma;
    return -std::log(y) - std::log(sigma) - 0.5 * LOG_2PI - 0.5 * z * z;
}
double lognormalCdf(double y, double mu, double sigma) {
    return (y <= 0.0) ? 0.0 : normalCdf((std::log(y) - mu) / sigma);
}
double lognormalSf(double y, double mu, double sigma) {
    return (y <= 0.0) ? 1.0 : normalSf((std::log(y) - mu) / sigma);
}

// -------------------------------- inputs ----------------------------------- //

struct TimeControl {
    double baseMinutes;       // e.g. 90
    double incrementSeconds;  // e.g. 30
    double assumedMaxMoves;   // soft cap (increment games are theoretically unbounded)
};

// Largest plausible wall-clock duration of one game, in minutes:
// both clocks can run down once, plus the increment earned over the moves played.
double maxGameDuration(const TimeControl& tc) {
    const double perPlayer = tc.baseMinutes + (tc.incrementSeconds / 60.0) * tc.assumedMaxMoves;
    return 2.0 * perPlayer;
}

struct LiveRound {
    int    totalBoards;                  // games in your section
    std::vector<double> finishedElapsed; // minutes-since-round-start for finished games
    double nowElapsed;                   // minutes since the round started (now)
};

struct Restaurant {
    std::string name;
    double travelOneWayMin;                 // by your chosen mode of travel
    std::vector<double> reportedInStoreMin; // crowd-sourced: order + wait + eat, in minutes
};

// ---------------- duration model fitted to the live board ------------------ //
//
// Finished games are exact observations. Running games are right-censored at
// nowElapsed (duration > nowElapsed) and MUST be included or the tail collapses.

struct DurationModel { double mu, sigma, dMin, dMax; };

double negLogPosterior(double mu, double sigma,
                       const std::vector<double>& finished,
                       int running, double nowElapsed,
                       double dMin, double mu0, double tau) {
    double ll = 0.0;
    for (double d : finished) {
        double y = d - dMin;
        if (y <= 0.0) y = 1e-6;
        ll += lognormalLogPdf(y, mu, sigma);          // exact observation
    }
    const double yc = nowElapsed - dMin;
    if (yc > 0.0 && running > 0) {
        double sf = std::max(lognormalSf(yc, mu, sigma), 1e-12);
        ll += running * std::log(sf);                 // right-censored contribution
    }
    const double dz = (mu - mu0) / tau;               // weak prior from the time control
    ll += -0.5 * dz * dz;                             // (matters early, washes out later)
    return -ll;
}

DurationModel fitDurationModel(const LiveRound& r, const TimeControl& tc, double dMin) {
    const double dMax = maxGameDuration(tc);
    const int running = r.totalBoards - static_cast<int>(r.finishedElapsed.size());

    const double typical = 0.55 * dMax;               // prior: a game runs ~55% of the ceiling
    const double mu0 = std::log(std::max(1.0, typical - dMin));
    const double tau = 0.5;

    auto cost = [&](double mu, double sg) {
        return negLogPosterior(mu, sg, r.finishedElapsed, running,
                               r.nowElapsed, dMin, mu0, tau);
    };

    // Coarse-to-fine grid search over (mu, sigma): robust, no external optimiser.
    double muLo = 3.0, muHi = 6.2, sgLo = 0.10, sgHi = 1.00;
    double bestMu = mu0, bestSg = 0.4;
    for (int pass = 0; pass < 3; ++pass) {
        const int N = 60, M = 40;
        double bMu = bestMu, bSg = bestSg, bC = std::numeric_limits<double>::infinity();
        for (int i = 0; i <= N; ++i) {
            const double mu = muLo + (muHi - muLo) * i / N;
            for (int j = 0; j <= M; ++j) {
                const double sg = sgLo + (sgHi - sgLo) * j / M;
                const double c = cost(mu, sg);
                if (c < bC) { bC = c; bMu = mu; bSg = sg; }
            }
        }
        bestMu = bMu; bestSg = bSg;
        const double muSpan = (muHi - muLo) / N * 3.0;
        const double sgSpan = (sgHi - sgLo) / M * 3.0;
        muLo = bestMu - muSpan;            muHi = bestMu + muSpan;
        sgLo = std::max(0.05, bestSg - sgSpan); sgHi = bestSg + sgSpan;
    }
    return DurationModel{bestMu, bestSg, dMin, dMax};
}

// ------------- round-end distribution = max over running games ------------- //
//
// A running game has lasted nowElapsed, so it is done by time s with probability
//   (F(s) - F(now)) / (1 - F(now)).
// The round is over by s only when ALL running games are:
//   G(s) = [ (F(s) - F(now)) / (1 - F(now)) ] ^ (#running).

double roundEndCdf(double s, const DurationModel& m, double nowElapsed, int running) {
    if (running <= 0)        return 1.0;   // nothing left to wait on
    if (s <= nowElapsed)     return 0.0;   // games still going => not over
    if (s >= m.dMax)         return 1.0;   // cannot exceed the ceiling
    const double Fnow = lognormalCdf(nowElapsed - m.dMin, m.mu, m.sigma);
    const double Fs   = lognormalCdf(s        - m.dMin, m.mu, m.sigma);
    double denom = 1.0 - Fnow;
    if (denom < 1e-12) denom = 1e-12;
    double ratio = (Fs - Fnow) / denom;
    ratio = std::min(1.0, std::max(0.0, ratio));
    return std::pow(ratio, static_cast<double>(running));
}

// Smallest s with roundEndCdf(s) >= p  (the p-quantile of the round-end time).
double roundEndQuantile(double p, const DurationModel& m, double nowElapsed, int running) {
    if (running <= 0) return nowElapsed;
    double lo = nowElapsed, hi = m.dMax;
    for (int it = 0; it < 80; ++it) {
        const double mid = 0.5 * (lo + hi);
        if (roundEndCdf(mid, m, nowElapsed, running) < p) lo = mid; else hi = mid;
    }
    return 0.5 * (lo + hi);
}

// ------------------------------ formatting --------------------------------- //

struct Clock { int h, m; };

Clock addMinutes(Clock c, double mins) {
    int total = c.h * 60 + c.m + static_cast<int>(std::lround(mins));
    total = ((total % (24 * 60)) + 24 * 60) % (24 * 60);
    return Clock{ total / 60, total % 60 };
}
std::string fmt(Clock c) {
    char buf[6];
    std::snprintf(buf, sizeof(buf), "%02d:%02d", c.h, c.m);
    return std::string(buf);
}
double mean(const std::vector<double>& v) {
    return v.empty() ? 0.0 : std::accumulate(v.begin(), v.end(), 0.0) / v.size();
}

} // namespace

int main() {
    // -------- 1. The situation (replace with live wall-chart data) -------- //
    TimeControl tc{ /*base*/ 90.0, /*increment sec*/ 30.0, /*assumed max moves*/ 90.0 };

    Clock roundStart{ 10, 0 };          // round began at 10:00

    LiveRound round;
    round.totalBoards     = 14;
    round.finishedElapsed = { 95, 102, 110, 118, 121, 128, 133, 140, 149, 156, 161 };
    round.nowElapsed      = 165;        // now = 165 min after the round started (12:45)

    double breakMinutes   = 5.0;        // next round starts this long after the last game

    Restaurant deli{ "Corner Deli", /*one-way min*/ 5.0,
                     /*reported in-store minutes*/ { 10, 12, 9, 14, 11, 13 } };

    double safetyMarginMin = 8.0;       // never cut it closer than this
    const double dMin      = 10.0;      // shortest realistic game (incl. walking to the board)

    // -------- 2. Fit and predict -------- //
    const int running = round.totalBoards - static_cast<int>(round.finishedElapsed.size());
    DurationModel model = fitDurationModel(round, tc, dMin);

    const double endEarly = roundEndQuantile(0.10, model, round.nowElapsed, running);
    const double endMed   = roundEndQuantile(0.50, model, round.nowElapsed, running);
    const double endLate  = roundEndQuantile(0.90, model, round.nowElapsed, running);

    const double startEarly = endEarly + breakMinutes;   // earliest plausible next-round start
    const double startMed   = endMed   + breakMinutes;

    const double avgFood       = mean(deli.reportedInStoreMin);
    const double tripMinutes   = 2.0 * deli.travelOneWayMin + avgFood;
    const double returnElapsed = round.nowElapsed + tripMinutes;

    // Headline: you miss the start if (round end + break) <= your return time.
    const double pMiss = roundEndCdf(returnElapsed - breakMinutes, model, round.nowElapsed, running);

    // -------- 3. Report -------- //
    std::cout << std::fixed << std::setprecision(0);
    std::cout << "Time control      : G/" << tc.baseMinutes << " + " << tc.incrementSeconds
              << "s  (ceiling ~" << maxGameDuration(tc) << " min/game)\n";
    std::cout << "Round started     : " << fmt(roundStart)
              << "   |  now " << fmt(addMinutes(roundStart, round.nowElapsed))
              << "  (" << round.nowElapsed << " min in)\n";
    std::cout << "Boards            : " << round.totalBoards << " total, "
              << round.finishedElapsed.size() << " finished, " << running << " still playing\n";
    std::cout << "Fitted log-normal : mu=" << std::setprecision(2) << model.mu
              << ", sigma=" << model.sigma << std::setprecision(0) << "\n\n";

    std::cout << "Predicted end of round (last game to finish):\n";
    std::cout << "   earliest 10% : " << fmt(addMinutes(roundStart, endEarly))
              << "    median : "      << fmt(addMinutes(roundStart, endMed))
              << "    late 90% : "    << fmt(addMinutes(roundStart, endLate)) << "\n";
    std::cout << "Next round starts ~" << breakMinutes << " min later:\n";
    std::cout << "   earliest plausible : " << fmt(addMinutes(roundStart, startEarly))
              << "    typical : "           << fmt(addMinutes(roundStart, startMed)) << "\n\n";

    std::cout << "Food run: " << deli.name << "\n";
    std::cout << "   " << deli.travelOneWayMin << " min each way + ~" << avgFood
              << " min in-store (avg of " << deli.reportedInStoreMin.size() << " reports)"
              << "  =>  round trip " << tripMinutes << " min\n";
    std::cout << "   back at " << fmt(addMinutes(roundStart, returnElapsed))
              << "  (" << returnElapsed << " min in)\n\n";

    std::cout << std::setprecision(1)
              << "Chance the round starts before you are back: " << (pMiss * 100.0) << "%\n"
              << std::setprecision(0);
    const double slackVsEarly = startEarly - returnElapsed;
    std::cout << "Slack vs earliest plausible start: " << slackVsEarly << " min\n\n";

    std::cout << "Recommendation: ";
    if (pMiss < 0.02 && slackVsEarly >= safetyMarginMin) {
        std::cout << "GO. Comfortable time for " << deli.name << ".\n";
    } else if (pMiss < 0.15 && slackVsEarly >= 0.0) {
        std::cout << "PROBABLY OK but tight. Be quick, or pick somewhere closer.\n";
    } else {
        std::cout << "RISKY. Skip it or grab something you can bring back -- "
                  << "too good a chance you miss the start of your game.\n";
    }
    return 0;
}
