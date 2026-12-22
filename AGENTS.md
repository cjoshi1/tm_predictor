# Working on tm_predictor

Read IMPLEMENTATION_STATUS.md first. Review open issues and resume at the first unverified gate. Consult IMPLEMENTATION_PLAN.md for scope and sequencing, custom_architecture_recommendation.md for the model and TEST_PLAN.md for acceptance criteria.

- Use the project .venv for development and isolated temporary environments for clean-install checks. Keep dependencies and platform locks in sync.
- Reuse PyTorch Forecasting wherever possible. Preserve the agreed public API and architecture. Keep custom code focused on missing capabilities.
- Implement one step at a time. Run its required cases and record evidence before advancing. A skipped mandatory test leaves the gate open. Add regression coverage for fixes.
- Update README.md as features become usable. Record decisions and deviations in the relevant plans.
- Before ending a session, update IMPLEMENTATION_STATUS.md with results, unresolved issues, resolutions, environment changes and the next action. Preserve issue history and link run reports.
