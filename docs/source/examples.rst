.. _examples:

Code examples
#############

.. note:: More examples will be provided on request.

Plot time series and power spectral density
*******************************************

Import the time series database, load data from file and plot all time series.

.. literalinclude:: examples/plot.py
   :language: python
   :linenos:
   :lines: 1-16

You can also select a subset of the timeseries (suports wildcards) as shown below.

.. literalinclude:: examples/plot.py
   :language: python
   :linenos:
   :lineno-start: 15
   :lines: 18-19

You can also plot the power spectral density of the selected time series. Because the 'surge' time series was sampled at
a varying time step the the time series are resampled to a constant time step of 0.1 seconds before the FFT.

.. literalinclude:: examples/plot.py
   :language: python
   :linenos:
   :lineno-start: 15
   :lines: 21-22

Count cycles using the Rainflow algorithm
*****************************************

.. note::
    Some of the syntax shown below is not applicable for ``version <= 4.6.1``, in particular the unpacking of cycles.
    The changes implemented since 4.6.1 are backwards compatible, however; the syntax suggested below is recommended due
    to better performance. One may also experience minor changes in rebinned cycles. Finally, the mesh established by
    :func:`qats.fatigue.rainflow.mesh()` (and used by :meth:`TimeSeries.plot_cycle_rangemean3d`) was not correct for
    version <= 4.6.1. For more details, please refer to the
    `release notes of 4.7.0 <https://github.com/dnvgl/qats/releases/tag/4.7.0>`_.

Fetch a single time series from the time series database, extract and visualize the cycle distribution using the
Rainflow algorithm.

.. literalinclude:: examples/rainflow.py
   :language: python
   :linenos:
   :lines: 1-29

.. figure:: img/ts_cycle_range.png
    :figclass: align-center
    :target: _images/ts_cycle_range.png

    Single cycle range distribution.

.. figure:: img/ts_cycle_range_mean.png
    :figclass: align-center
    :target: _images/ts_cycle_mean_range.png

    Single cycle range-mean distribution.

.. figure:: img/ts_cycle_range_mean_3d.png
    :figclass: align-center
    :target: _images/ts_cycle_range_mean_3d.png

    Single 3D cycle range-mean distribution

Compare the cycle range and range-mean distribution from several time series using the methods on the TsDB class.

.. literalinclude:: examples/rainflow.py
   :language: python
   :linenos:
   :lineno-start: 30
   :lines: 30-34

.. figure:: img/tsdb_cycle_range.png
    :figclass: align-center
    :target: _images/tsdb_cycle_range.png

    Comparison of several cycle range distributions.

.. figure:: img/tsdb_cycle_range_mean.png
    :figclass: align-center
    :target: _images/tsdb_cycle_range_mean.png

    Comparison of several cycle range-mean distributions.


Calculate fatigue damage in mooring lines
*****************************************

Using a traditional S-N curve with constant slope and intercept.

.. literalinclude:: examples/mooring_fatigue.py
   :language: python
   :linenos:
   :lines: 1-


Apply low-pass and high-pass filters to time series
***************************************************

Initiate time series database and load time series file in one go. Plot the low-passed and high-passed time series and
the sum of those.

.. literalinclude:: examples/timeseries_filter.py
   :language: python
   :linenos:
   :lines: 1-


Tail fitting with Weibull
*************************

Fit a Weibull distribution to the 20% largest maxima, often called tail fitting, with
:meth:`~qats.stats.weibull.Weibull.fit`: by a censored least squares fit to all maxima, and by a maximum likelihood fit
to the exceedances of the threshold value u as a sample of their own. The fitted distribution keeps its fit settings in
:attr:`~qats.stats.weibull.Weibull.fit_info`, and :meth:`~qats.stats.weibull.Weibull.plot` uses them to show which
maxima were fitted. A fit to the exceedances is drawn as fitted, with only the exceedances and the distribution
conditional on exceeding u (``view="exceedances"``, the default), or with all maxima (``view="full-sample"``). The
exceedances view checks the fit as it was made. The full-sample view compares it with a censored fit, and shows the
distribution of all maxima that the extremes are derived from. The next example compares more tail fits through :meth:`~qats.TimeSeries.stats`, with the extremes derived from them.

.. literalinclude:: examples/tail_fitting.py
   :language: python
   :linenos:
   :lines: 1-

.. figure:: img/weibull_tail_fit.png
    :figclass: align-center
    :target: _images/weibull_tail_fit.png

    Left: the censored fit. Middle and right: the same fit to the exceedances, drawn with all maxima
    (``view="full-sample"``) and as fitted (``view="exceedances"``). All on Rayleigh paper. The maxima outside the
    tail are faded, and u is dashed. In the right panel the exceedances are ranked among themselves, and the
    probability axis is conditional on exceeding u: P there is 1 - p(1 - P) on the middle panel's axis, where
    p = 0.201 is the fraction of maxima above u.


Weibull fits to the tail of the maxima
**************************************

Fit the Weibull distribution to all maxima of a time series, or only to the largest 20%, with
:meth:`~qats.TimeSeries.stats`: censored fits to all maxima, where the smaller maxima count only by their number,
and fits to the maxima above a threshold value as a sample of their own. The table compares the fitted parameters and
the 3-hour extremes derived from each fit. The Notes of :meth:`~qats.TimeSeries.stats` describe the options. The figure
shows each fit on Rayleigh paper, with the coordinates from :func:`~qats.stats.paper.probability_paper`. Pass
``paper="weibull"`` for Weibull paper.

.. literalinclude:: examples/weibull_tail_fits.py
   :language: python
   :linenos:
   :lines: 1-

.. figure:: img/weibull_tail_fits.png
    :figclass: align-center
    :target: _images/weibull_tail_fits.png

    The maxima and the fitted distributions on Rayleigh paper. The maxima used in each fit are opaque, the others
    faded. The fits to the exceedances are drawn with all maxima (``view="full-sample"``), like the other fits.


Weibull fit with fixed location parameter
*****************************************

Fit only the scale and shape parameters of the Weibull distribution to the largest 13% of the peak sample, with the
location parameter fixed at the mean level, and compare the least squares fit with the censored maximum likelihood
fit.

.. literalinclude:: examples/weibull_fixed_location.py
   :language: python
   :linenos:
   :lines: 1-


.. _gumbel_realisations:

Gumbel fit to the maxima of several realisations
************************************************

Simulations of the same sea state with different seeds are realisations of one stationary process, and the largest
value of each is a sample of the extreme value distribution. The example fits Gumbel distributions to the 3-hour maxima
of the top tension of a catenary riser from 20 simulations, by each method and with two kinds of plotting positions,
and draws them on Gumbel paper with :func:`~qats.stats.paper.probability_paper`, the same fits and plot as the Extremes
CDF tab of the desktop application. It compares the most probable maximum (about the 0.37 quantile) and the 0.90
quantile with those estimated from each realisation alone, by :meth:`~qats.TimeSeries.stats` from Weibull fits to its
global maxima.

The largest tension maxima are short peaks after near-slack. A Weibull fit to all global maxima describes the bulk of
the maxima and gives clearly lower extremes than the realisations show. The fit to the exceedances with the location
parameter at the threshold value gives the estimates from single realisations that are typically closest to the Gumbel
fits.

The censored least squares fit is shown as a warning. Its median is close to the Gumbel fits, but the estimates from
single realisations scatter widely: one gives a 0.90 quantile of 414 kN, while the largest of all 20 maxima is 295 kN.
Least squares on the cumulative probability puts little weight on the largest maxima, and with the location parameter
fitted too, very different tails fit almost equally well. The ranges in the table are the scatter of the estimates
between the realisations, not the spread of the maxima in the figure.

.. literalinclude:: examples/gumbel_realisations.py
   :language: python
   :linenos:
   :lines: 1-

.. code-block:: text

    20 maxima of 3 hours, from 225.3 to 295.0 kN

    Gumbel fit to the maxima                 loc  scale    p_37    p_90
    pwm                                    247.7  15.26   247.8   282.0
    msm                                    248.3  14.24   248.3   280.3
    mle                                    247.8  15.97   247.9   283.7
    lse, median ranks                      248.8  17.06   248.9   287.1
    lse, Gringorten                        248.9  16.71   249.0   286.5

    Per realisation: mean, median (range)                        p_37                        p_90
    Weibull, all maxima, pwm               223.7, 224.0 (216.4-229.8)  242.7, 243.0 (232.4-251.4)
    Weibull, censored 20% tail, lse        251.2, 246.2 (224.2-317.6)  290.1, 280.1 (243.5-413.7)
    Weibull, exceedances 20%, mle, loc u   245.5, 245.7 (228.2-266.0)  278.8, 278.4 (251.1-312.8)

.. figure:: img/gumbel_realisations.png
    :figclass: align-center
    :target: _images/gumbel_realisations.png

    The maxima of the 20 realisations and the fitted Gumbel distributions on Gumbel paper, with median rank plotting
    positions.


Units from MATLAB files
***********************

Files in the SINTEF Ocean test data exchange format store a unit for each channel, which QATS reads into
``TimeSeries.unit``.

.. literalinclude:: examples/mat_units.py
   :language: python
   :linenos:
   :lines: 1-


Read OpenFAST results
*********************

QATS reads OpenFAST text (``.out``) and binary (``.outb``) output files, also those written by the module drivers, with
the channel units. Binary files usually store each channel as 16-bit integers scaled to the channel's range, so their
values are accurate to about 1/65535 of that range.

.. literalinclude:: examples/openfast.py
   :language: python
   :linenos:
   :lines: 1-


Post-process OrcaFlex results
*****************************

OrcaFlex results are read through Orcina's Python interface, ``OrcFxAPI``, which computes each result on request: for
an object, a variable and, for lines, a point along the line. A short script extracts the time histories you need
into a ``TsDB``; from there, statistics, extremes and fatigue work as for any other file, and the series can be
exported to a file the QATS GUI opens. The same pattern works for any simulation tool with a Python interface.

.. note::

   This example requires OrcaFlex with a licence and the ``OrcFxAPI`` package, so it is not run when the
   documentation is built. It was written for OrcaFlex 11.6.

.. literalinclude:: examples/orcaflex.py
   :language: python
   :linenos:
   :lines: 1-


Read Bladed results
*******************

Bladed writes each output group as a header file (``.%NN``) and a data file (``.$NN``); open the header. Units are
given in SI. Groups with a second axis, such as stations along a blade, give one series per variable and station.

.. literalinclude:: examples/bladed.py
   :language: python
   :linenos:
   :lines: 1-


Choose a file reader and add your own
*************************************

List the available file readers, choose a reader for a file whose name does not tell its format, and add a reader for
a file format of your own in a script. To make a reader available in every script and in the GUI, put it in a package
that registers it through the ``qats.readers`` entry point group (see :ref:`reader_plugins`).

.. literalinclude:: examples/reader_registry.py
   :language: python
   :linenos:
   :lines: 1-


Merge files and export to different format
******************************************

.. todo:: Coming soon
