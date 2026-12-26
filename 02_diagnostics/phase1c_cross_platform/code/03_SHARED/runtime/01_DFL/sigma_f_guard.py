from __future__ import annotations
class ScientificSettingUnfrozen(RuntimeError): pass
class SigmaFCalibrationGuard:
 """Interface gate only. No calibration formula is invented here."""
 def __init__(self, rule_id=None, calibrator=None): self.rule_id=rule_id;self.calibrator=calibrator
 def calibrate(self,residuals,split_name):
  if split_name!='validation': raise ScientificSettingUnfrozen('sigma_f calibration is validation-only')
  if not self.rule_id or self.calibrator is None: raise ScientificSettingUnfrozen('numeric sigma_f rule is not frozen; interface passed but calibration is blocked')
  return float(self.calibrator(residuals))
