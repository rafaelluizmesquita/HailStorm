20220514
**I am debating whether we'd like to use MSIS and/or IRI as part of our simulation.**

MSIS unequivocally uses geodetic coordinates, while I am not sure what IRI uses. (IRI source code indicates use of either "geographic" or "geomagnetic" coordinates.)


## The case for my claim that the MSIS python module uses geodetic

When we do `import msis2` and something like `msisout = msis2.run(T0,z_km,glat,glon)`, what happens is the following.

1. In `/usr/local/src/python/nrlmsis2.0/src/msis2/__init__.py`, the function `run` is called. 
2. `run` runs a cmd-line program called `msisdriver` that takes "glat" and "glon" as input.
3. `msisdriver.f90` explicitly declares `real :: glat, glon ! geodetic latitude, longitude [deg]`


## The case for my claim that the IRI python module is ambiguous

### Exhibit A
If I run this command 
```
find /usr/local/lib/python3.8/dist-packages/iri2016 -type f -iname '*.f90' -o -iname '*.for' -print0 | xargs -0 grep -H -i "geod"
```
I get plenty showing that geodetic coordinates are used, while if I run this command
```
find /usr/local/lib/python3.8/dist-packages/iri2016 -type f -iname '*.f90' -o -iname '*.for' -print0 | xargs -0 grep -H -i "geoc"
```
there's plenty of evidence that geocentric coordinates are also used


### Exhibit B -- the paper trail

When we do `import iri2016` and something like `iritmp = iri2016.IRI(T0,altkmrange,glat,glon)`, what happens is the following.


1. From `/usr/local/lib/python3.8/dist-packages/iri2016/__init__.py`, `IRI` is imported from `.base`
2. In `base.py`, the command-line program `iri2016_driver` is executed and its output is parsed. Check it out:
```
# in /usr/local/lib/python3.8/dist-packages/iri2016/base.py
    iri_name = "iri2016_driver"
    if os.name == "nt":
        iri_name += ".exe"
```

3. In the source code for the cmdline program, `iri2016_driver.f90`, a parameter `jmag` is set to 0 to signal that "geographic" coordinates are being used. See:
```
# in iri2016_driver.f90
integer, parameter :: jmag = 0
call IRI_SUB(JF,JMAG,glat,glon,IYYYY,MMDD,DHOUR+25., &

#in IRI_SUB routine of irisub.for
C         JMAG          =0 geographic   = 1 geomagnetic coordinates

```

**The message? when we call 'iri2016.IRI' from python and provide glat, glon, we are giving "geographic" coordinates. I can't tell whether these are geodetic or not. They probably are.**
