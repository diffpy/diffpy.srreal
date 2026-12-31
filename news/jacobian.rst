**Added:**

* ``PDFCalculator`` and ``DebyePDFCalculator`` now provide
  ``getPDFDerivatives``, which returns analytic derivatives of the PDF with
  respect to envelope, peak width, lattice, position, displacement and
  occupancy parameters as a NumPy array with one row per parameter.
  A dict mapping parameters to factors requests one row for a shared
  fit variable, such as the edge of a cubic cell.
  ``hasPDFDerivative`` tells whether a parameter is available for the
  current calculation.
  With a CUDA kernel selected, the pair sums of the derivatives run on
  the device.

**Changed:**

* <news item>

**Deprecated:**

* <news item>

**Removed:**

* <news item>

**Fixed:**

* <news item>

**Security:**

* <news item>
