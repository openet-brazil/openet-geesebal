import pprint

import ee

import openet.core.common

from openet.geesebal import openet_landsat as landsat
from openet.geesebal import meteorology as meteorology
from openet.geesebal import model
from openet.geesebal import utils
import warnings


def lazy_property(fn):
    """Decorator that makes a property lazy-evaluated
    https://stevenloria.com/lazy-properties/
    """
    attr_name = "_lazy_" + fn.__name__

    @property
    def _lazy_property(self):
        if not hasattr(self, attr_name):
            setattr(self, attr_name, fn(self))
        return getattr(self, attr_name)

    return _lazy_property


class Image:
    """Google Earth Engine SEBAL - GEESEBAL for Landsat image"""

    _C2_LST_CORRECT = False  # Enable (True) C2 LST correction to recalculate LST

    def __init__(
        self,
        image,
        meteorology_source_inst="NASA/NLDAS/FORA0125_H002",
        meteorology_source_daily="IDAHO_EPSCOR/GRIDMET",
        elevation_source="USGS/SRTMGL1_003",
        ndvi_cold=5,
        ndvi_hot=10,
        lst_cold=20,
        lst_hot=20,
        **kwargs,
    ):
        """Construct a generic GEESEBAL Image

        Parameters
        ----------
        image : ee.Image
            A "prepped" GEESEBAL input image.
            Image must have bands: albedo, emissivity, lst, ndvi, ndwi, savi
            Image must have properties:
                SUN_ELEVATION, system:id, system:index, system:time_start
        meteorology_source_inst : str, optional
            Instantaneous meteorology source collection ID.
            Collection supported:
                NLDAS2: NASA/NLDAS/FORA0125_H002
                ERA5-Land: ECMWF/ERA5_LAND/HOURLY
        meteorology_source_daily : str
            Daily meteorology source collection ID.
            Collection supported:
                GRIDMET: IDAHO_EPSCOR/GRIDMET
                ERA5-Land: projects/openet/assets/meteorology/era5land/sa/daily
        elevation_source : str, optional
            Elevation source image ID.  The default is "USGS/SRTMGL1_003".
        ndvi_cold : int, ee.Number, optional
            NDVI Percentile value to determinate cold pixel
        ndvi_hot : int, ee.Number, optional
            NDVI Percentile value to determinate hot pixel
        lst_cold : int, ee.Number, optional
            LST Percentile value to determinate cold pixel
        lst_hot : int, ee.Number, optional
            LST Percentile value to determinate hot pixel
        kwargs : dict, optional
            et_reference_source : str, float
                Reference ET source (the default is None).
                Parameter is required if computing 'et_fraction' or 'et_reference'.
            et_reference_band : str
                Reference ET band name (the default is None).
                Parameter is required if computing 'et_fraction' or 'et_reference'.
            et_reference_factor : float, None
                Reference ET scaling factor.  The default is None which is
                equivalent to 1.0 (or no scaling).
            et_reference_resample : {'nearest', 'bilinear', 'bicubic', None}
                Reference ET resampling.  The default is None which is
                equivalent to nearest neighbor resampling.
            flag_g: {'default', 'g_brazil'}, optional
                Geographic identifier for selecting soil heat flux function.
                Options: 'default' to global and 'g_brazil' to Brazil.
            landcover_source : str, optional
                Landcover source image ID.  The default is "USGS/SRTMGL1_003".

        Notes
        -----
        Standard percentiles are from Allen et al. (2013)

        """
        # Image
        self.image = image

        # Copy system properties
        self._id = self.image.get("system:id")
        self._index = self.image.get("system:index")
        self._time_start = self.image.get("system:time_start")
        self._properties = {
            "system:index": self._index,
            "system:time_start": self._time_start,
            "image_id": self._id,
        }
        # Build SCENE_ID from the (possibly merged) system:index
        scene_id = ee.List(ee.String(self._index).split("_")).slice(-3)
        self._scene_id = (ee.String(scene_id.get(0)).cat("_")
                          .cat(ee.String(scene_id.get(1))).cat("_")
                          .cat(ee.String(scene_id.get(2)))
        )
        self.sun_elevation = ee.Number(self.image.get('SUN_ELEVATION'))

        # Build WRS2_TILE from the scene_id
        self._wrs2_tile = ee.String("p").cat(self._scene_id.slice(5, 8)).cat("r").cat(self._scene_id.slice(8, 11))

        # Set server side date/time properties using the "system:time_start"
        self._date = ee.Date(self._time_start)
        self._year = ee.Number(self._date.get("year"))
        self._month = ee.Number(self._date.get("month"))
        self._start_date = ee.Date(utils.date_to_time_0utc(self._date))
        self._end_date = self._start_date.advance(1, "day")
        self._doy = ee.Number(self._date.getRelative("day", "year")).add(1).int()

        # Model input parameters
        self._meteorology_source_inst = meteorology_source_inst
        self._meteorology_source_daily = meteorology_source_daily
        self._elevation_source = elevation_source
        self._ndvi_cold = ndvi_cold
        self._ndvi_hot = ndvi_hot
        self._lst_cold = lst_cold
        self._lst_hot = lst_hot

        try:
            self.flag_g = kwargs["flag_g"]
        except:
            self.flag_g = 'default'

        # Landcover parameters (only needed if using Brazil non-crop G function)
        # if self.flag_g == 'g_brazil':
        try:
            self.landcover_source = kwargs["landcover_source"]
        except:
            self.landcover_source = None
        # try:
        #     self.landcover_band = kwargs["landcover_band"]
        # except:
        #     self.landcover_band = None
        # try:
        #     self.landcover_ag_classes = kwargs["landcover_ag_classes"]
        #     if isinstance(self.landcover_ag_classes, str):
        #         self.landcover_ag_classes = [
        #             int(c.strip()) for c in self.landcover_ag_classes.split(",") if c.strip()
        #         ]
        # except:
        #     self.landcover_ag_classes = None

        # Reference ET parameters
        try:
            self.et_reference_source = kwargs["et_reference_source"]
        except:
            self.et_reference_source = None
        try:
            self.et_reference_band = kwargs["et_reference_band"]
        except:
            self.et_reference_band = None
        try:
            self.et_reference_factor = kwargs["et_reference_factor"]
        except:
            self.et_reference_factor = None
        try:
            self.et_reference_resample = kwargs["et_reference_resample"]
        except:
            self.et_reference_resample = None

        # Check reference ET parameters
        if self.et_reference_factor and not utils.is_number(self.et_reference_factor):
            raise ValueError("et_reference_factor must be a number")
        if self.et_reference_factor and (self.et_reference_factor < 0):
            raise ValueError("et_reference_factor must be greater than zero")
        resample_methods = ["nearest", "bilinear", "bicubic"]
        if self.et_reference_resample and (self.et_reference_resample.lower() not in resample_methods):
            raise ValueError("unsupported et_reference_resample method")

        self.geometry = self.image.select(0).geometry()
        self.proj = self.image.select(0).projection()
        self.latlon = ee.Image.pixelLonLat().reproject(self.proj)
        self.coords = self.latlon.select(["longitude", "latitude"])

        # Image projection and geotransform
        self.crs = image.projection().crs()
        self.transform = ee.List(ee.Dictionary(ee.Algorithms.Describe(image.projection())).get("transform"))

    @classmethod
    def from_image_id(cls, image_id, **kwargs):
        """Constructs a GEESEBAL Image instance from an image ID

        Parameters
        ----------
        image_id : str
            An earth engine image ID.
            (i.e. 'LANDSAT/LC08/C02/T1_L2/LC08_044033_20170716')
        kwargs
            Keyword arguments to pass through to model init.

        Returns
        -------
        new instance of Image class
        """

        collection_methods = {
            "LANDSAT/LT04/C02/T1_L2": "from_landsat_c2_sr",
            "LANDSAT/LT05/C02/T1_L2": "from_landsat_c2_sr",
            "LANDSAT/LE07/C02/T1_L2": "from_landsat_c2_sr",
            "LANDSAT/LC08/C02/T1_L2": "from_landsat_c2_sr",
            "LANDSAT/LC09/C02/T1_L2": "from_landsat_c2_sr",
        }

        try:
            method_name = collection_methods[image_id.rsplit("/", 1)[0]]
        except KeyError:
            raise ValueError(f"unsupported collection ID: {image_id}")
        except Exception as e:
            raise Exception(f"unhandled exception: {e}")

        method = getattr(Image, method_name)

        return method(ee.Image(image_id), **kwargs)

    @classmethod
    def from_landsat_c2_sr(cls, sr_image, cloudmask_args={}, **kwargs):
        """Returns a GEESEBAL Image instance from a Landsat Collection 2 SR image

        Parameters
        ----------
        sr_image : ee.Image, str
            A raw Landsat Collection 2 SR image or image ID.
        cloudmask_args : dict
            keyword arguments to pass through to cloud mask function
        kwargs : dict
            Keyword arguments to pass through to Image init function.
            c2_lst_correct : boolean, optional
                Apply the Landsat Collection 2 LST emissivity correction.
            lst_source : str, optional
                If lst_source is set, force c2_lst_correct to be False

        Returns
        -------
        Image
        """

        sr_image = ee.Image(sr_image)

        # Use the SPACECRAFT_ID property identify each Landsat type
        spacecraft_id = ee.String(sr_image.get("SPACECRAFT_ID"))

        # Rename bands to generic names
        input_bands = ee.Dictionary({
            "LANDSAT_4": ["SR_B1", "SR_B2", "SR_B3", "SR_B4", "SR_B5", "SR_B7"],
            "LANDSAT_5": ["SR_B1", "SR_B2", "SR_B3", "SR_B4", "SR_B5", "SR_B7"],
            "LANDSAT_7": ["SR_B1", "SR_B2", "SR_B3", "SR_B4", "SR_B5", "SR_B7"],
            "LANDSAT_8": ["SR_B1", "SR_B2", "SR_B3", "SR_B4", "SR_B5", "SR_B6", "SR_B7"],
            "LANDSAT_9": ["SR_B1", "SR_B2", "SR_B3", "SR_B4", "SR_B5", "SR_B6", "SR_B7"],
        })
        output_bands = ee.Dictionary({
            "LANDSAT_4": ["blue", "green", "red", "nir", "swir1", "swir2"],
            "LANDSAT_5": ["blue", "green", "red", "nir", "swir1", "swir2"],
            "LANDSAT_7": ["blue", "green", "red", "nir", "swir1", "swir2"],
            "LANDSAT_8": ["ultra_blue", "blue", "green", "red", "nir", "swir1", "swir2"],
            "LANDSAT_9": ["ultra_blue", "blue", "green", "red", "nir", "swir1", "swir2"],
        })
        scalars = ee.Dictionary({
            "LANDSAT_4": [0.0000275] * 6,
            "LANDSAT_5": [0.0000275] * 6,
            "LANDSAT_7": [0.0000275] * 6,
            "LANDSAT_8": [0.0000275] * 7,
            "LANDSAT_9": [0.0000275] * 7,
        })
        offsets = ee.Dictionary({
            "LANDSAT_4": [-0.2] * 6,
            "LANDSAT_5": [-0.2] * 6,
            "LANDSAT_7": [-0.2] * 6,
            "LANDSAT_8": [-0.2] * 7,
            "LANDSAT_9": [-0.2] * 7,
        })

        prep_image = (
            sr_image.select(input_bands.get(spacecraft_id), output_bands.get(spacecraft_id))
            .multiply(ee.Image.constant(ee.List(scalars.get(spacecraft_id))))
            .add(ee.Image.constant(ee.List(offsets.get(spacecraft_id))))
        )

        # CGM - Need to come up with a more robust approach,
        #   but this seems to work for now

        albedo_image = ee.Algorithms.If(
            ee.List(["LANDSAT_8", "LANDSAT_9"]).contains(spacecraft_id),
            landsat.albedo_l89(prep_image),
            landsat.albedo_l457(prep_image),
        )
        # qa_image = sr_image.select(['QA_PIXEL'])
        cloud_mask = ee.Algorithms.If(
            ee.List(["LANDSAT_8", "LANDSAT_9"]).contains(spacecraft_id),
            landsat.cloud_mask_C2_l89(sr_image),
            landsat.cloud_mask_C2_l457(sr_image),
        )

        # Prep the input LST image
        # Parse the "lst_source" and "c2_lst_correct" keyword arguments
        # Force the LST correction flag to False if the LST source parameter is set
        if ('lst_source' in kwargs.keys()) and kwargs['lst_source']:
            c2_lst_correct = False
        elif 'c2_lst_correct' in kwargs.keys():
            assert isinstance(kwargs['c2_lst_correct'], bool), "selection type must be a boolean"
            # Remove from kwargs since it is not a valid argument for Image init
            c2_lst_correct = kwargs.pop('c2_lst_correct')
        else:
            c2_lst_correct = cls._C2_LST_CORRECT

        # LST can be built using the corrected emissivity proposed for collection 3,
        #   read from a separate source, or read from the source level 2 image
        if c2_lst_correct:
            lst_image = openet.core.common.landsat_c2_sr_lst_correct(sr_image)
        elif ('lst_source' in kwargs.keys()) and kwargs['lst_source']:
            # Use an LST image from a separate LST source collection
            # Leaving param in kwargs for now so it will be written as an output property
            # Can't use the LST band as the mask since it may have emissivity holes
            lst_image = landsat.lst_source_image(
                lst_source=kwargs['lst_source'], mask_image=sr_image.select(['SR_B3'])
            )
        else:
            lst_bands = ee.Dictionary({
                'LANDSAT_4': ['ST_B6'],
                'LANDSAT_5': ['ST_B6'],
                'LANDSAT_7': ['ST_B6'],
                'LANDSAT_8': ['ST_B10'],
                'LANDSAT_9': ['ST_B10'],
            })
            lst_image = (
                sr_image.select(lst_bands.get(spacecraft_id), ['lst'])
                .multiply(0.00341802).add(149.0)
            )

        # Build the input image
        input_image = ee.Image([
            albedo_image,
            landsat.emissivity(prep_image),
            lst_image,
            landsat.ndvi(prep_image),
            landsat.ndwi(prep_image),
            landsat.savi(prep_image),
        ])

        # Apply the cloud mask and add properties
        input_image = input_image.updateMask(cloud_mask).set({
            "system:index": sr_image.get("system:index"),
            "system:time_start": sr_image.get("system:time_start"),
            "system:id": sr_image.get("system:id"),
            "SUN_ELEVATION": sr_image.get("SUN_ELEVATION"),
        })

        # Instantiate the class
        return cls(input_image, **kwargs)

    def calculate(self, variables=["ndvi", "lst", "et", "et_fraction"]):
        """Return a multiband image of calculated variables

        Parameters
        ----------
        variables : list

        Returns
        -------
        ee.Image
        """

        output_images = []
        for v in variables:
            if v.lower() == "et":
                output_images.append(self.et.float())
            elif v.lower() == "et_fraction":
                output_images.append(self.et_fraction.float())
            elif v.lower() == "et_reference":
                output_images.append(self.et_reference.float())
            elif v.lower() == "lst":
                output_images.append(self.lst.float())
            elif v.lower() == "ndvi":
                output_images.append(self.ndvi.float())
            elif v.lower() == "mask":
                output_images.append(self.mask)
            elif v.lower() == "time":
                output_images.append(self.time)
            else:
                raise ValueError(f"unsupported variable: {v}")

        return ee.Image(output_images).set(self._properties)

    @lazy_property
    def et(self):

        # Meteo source
        # TODO: Switch these variables to lazy_properties
        # TODO: Add support for generic image collections
        # TODO: Add support for other common sources
        if (self._meteorology_source_inst == "NASA/NLDAS/FORA0125_H002") and \
                (self._meteorology_source_daily == "IDAHO_EPSCOR/GRIDMET"):
            tmin, tmax, tair, ux, rh, rs_inst, rs_24h, tfac = meteorology.nldas_gridmet(
                self._time_start, self._meteorology_source_inst, self._meteorology_source_daily,
            )
        elif ((self._meteorology_source_inst == "ECMWF/ERA5_LAND/HOURLY") and
              ("era5land" in self._meteorology_source_daily.lower() or
               "era5_land" in self._meteorology_source_daily.lower())):
            # projects/openet/assets/meteorology/era5land/na/daily
            # projects/openet/assets/meteorology/era5land/sa/daily
            # projects/openet/assets/meteorology/era5land/eu/daily
            # ECMWF/ERA5_LAND/DAILY_AGGR
            #   Downwelling solar band name is slightly different in this function
            #   and may not run as is
            tmin, tmax, tair, ux, rh, rs_inst, rs_24h, tfac = meteorology.era5land(
                self._time_start, self._meteorology_source_inst, self._meteorology_source_daily,
            )
        else:
            raise Exception("Unsupported meteorology source(s)")

        et = model.et(
            ndvi=self.ndvi,
            ndwi=self.ndwi,
            lst=self.lst,
            albedo=self.albedo,
            emissivity=self.emissivity,
            savi=self.savi,
            tmin=tmin,
            tmax=tmax,
            tair=tair,
            ux=ux,
            rh=rh,
            rs_inst=rs_inst,
            rs_24h=rs_24h,
            tfac=tfac,
            elevation=self.elevation,
            coords=self.coords,
            sun_elevation=self.sun_elevation,
            time_start=self._time_start,
            geometry_image=self.geometry,
            proj=self.proj,
            flag_g=self.flag_g,
            crop_mask=self.crop_mask,
            ndvi_cold=self._ndvi_cold,
            ndvi_hot=self._ndvi_hot,
            lst_cold=self._lst_cold,
            lst_hot=self._lst_hot,
        )

        return et.set(self._properties)

    @lazy_property
    def et_reference(self):
        """Reference ET for the image date"""
        if utils.is_number(self.et_reference_source):
            # Interpret numbers as constant images
            # CGM - Should we use the ee_types here instead?
            #   i.e. ee.ee_types.isNumber(self.et_reference_source)
            et_reference_img = ee.Image.constant(self.et_reference_source)
        elif type(self.et_reference_source) is str:
            # Assume a string source is an image collection ID (not an image ID)
            et_reference_coll = (
                ee.ImageCollection(self.et_reference_source)
                .filterDate(self._start_date, self._end_date)
                .select([self.et_reference_band])
            )
            et_reference_img = ee.Image(et_reference_coll.first())
            if self.et_reference_resample in ["bilinear", "bicubic"]:
                et_reference_img = (
                    et_reference_img
                    .reproject(self.image.projection())
                    .resample(self.et_reference_resample)
                )
        else:
            raise ValueError(f"unsupported et_reference_source: {self.et_reference_source}")

        if self.et_reference_factor:
            et_reference_img = et_reference_img.multiply(self.et_reference_factor)

        return et_reference_img.rename(["et_reference"]).set(self._properties)

        # # Map ETr values directly to the input (i.e. Landsat) image pixels
        # # The benefit of this is the ETr image is now in the same crs as the
        # #   input image.  Not all models may want this though.
        # # Note, doing this will cause the reference ET to be cloud masked.
        # return (
        #     self.ndvi.multiply(0).add(et_reference_img)
        #     .rename(['et_reference']).set(self._properties)
        # )
    
    @lazy_property
    def et_fraction(self):
        """Fraction of reference ET (equivalent to the Kc)"""
        return self.et.divide(self.et_reference).rename(["et_fraction"]).set(self._properties)

    @lazy_property
    def elevation(self):

        # TODO: Add support for elevation image collections or tiles
        if utils.is_number(self._elevation_source):
            elev_img = ee.Image.constant(float(self._elevation_source))
        elif isinstance(self._elevation_source, ee.computedobject.ComputedObject):
            elev_img = self._elevation_source
        elif isinstance(self._elevation_source, str):
            elev_img = ee.Image(self._elevation_source)
        else:
            raise ValueError(f"Unsupported elevation_source: {self._elevation_source}\n")

        return elev_img.select([0], ["elevation"])

    @lazy_property
    def crop_mask(self):

        # The crop_mask is only needed if the custom G function for Brazil is being used
        #   and is built from the MapBiomas product
        # Long term there may be support for other G functions
        #   or applying the Brazil G function using other landcover datasets
        if utils.is_number(self.landcover_source):
            crop_mask = ee.Image.constant(int(self.landcover_source))
        elif self.flag_g.lower() == 'g_brazil':
            # MapBiomas classification for the image year
            # There are separate bands for each year named "classification_YYYY"
            lc_img = ee.Image(
                'projects/mapbiomas-public/assets/brazil/lulc/collection11/'
                'mapbiomas_brazil_collection11_coverage_v3'
            )
            lc_years = lc_img.bandNames().map(
                lambda name: ee.Number.parse(ee.String(name).replace('classification_', ''))
            )
            lc_year = (
                ee.Number(self._year)
                .max(lc_years.reduce(ee.Reducer.min()))
                .min(lc_years.reduce(ee.Reducer.max()))
            )
            lc_band = ee.String('classification_').cat(lc_year.format())

            # TODO: Switch to only being a list of non-zero classes and set zero as default
            map_classes = ee.List([
                 1,  3,  4,  5,  6, 49, 10, 11, 12, 32, 29, 50, 14, 15, 18, 19, 39, 20, 40,
                62, 41, 36, 46, 47, 35, 48,  9, 21, 22, 23, 24, 30, 75, 25, 26, 33, 31, 27
            ])
            new_classes = ee.List([
                 1,  1,  2,  0,  0,  0,  0,  0,  3,  0,  0,  0,  0,  4,  4,  4,  4,  4,  4,
                 4,  4,  4,  4,  4,  4,  4,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0
            ])
            crop_mask = lc_img.select(lc_band).remap(map_classes, new_classes).eq(4)
        elif self.landcover_source in ['ESA/WorldCover/v100/2020']:
            landcover_ag_classes = [30, 40, 90]
            crop_mask = ee.Image(self.landcover_source).remap(
                landcover_ag_classes, [1] * len(landcover_ag_classes), 0
            )
        # elif isinstance(self.landcover_source, str):
        #     if self.landcover_band:
        #         crop_mask = ee.Image(self.landcover_source).select([self.landcover_band])
        #     else:
        #         crop_mask = ee.Image(self.landcover_source).select([0])
        #     crop_mask = crop_mask.remap(
        #         self.landcover_ag_classes, [1] * len(self.landcover_ag_classes), 0
        #     )
        else:
            return None
            # raise ValueError(f"Unsupported landcover_source: {self.landcover_source}\n")

        return crop_mask.rename('crop_mask').set(self._properties)

    @lazy_property
    def albedo(self):

        return self.image.select(["albedo"]).set(self._properties)

    @lazy_property
    def emissivity(self):

        return self.image.select(["emissivity"]).set(self._properties)

    @lazy_property
    def lst(self):

        return self.image.select(["lst"]).set(self._properties)

    @lazy_property
    def ndvi(self):

        return self.image.select(["ndvi"]).set(self._properties)

    @lazy_property
    def ndwi(self):

        return self.image.select(["ndwi"]).set(self._properties)

    @lazy_property
    def savi(self):

        return self.image.select(["savi"]).set(self._properties)

    # CGM - The mask band is currently needed for the time band
    # If the model does not do any additional masking we might be able to
    #   build the mask from the NDVI or QA band instead.
    @lazy_property
    def mask(self):
        """Mask of all active pixels (based on the final et)"""

        mask = self.et.multiply(0).add(1).uint8().updateMask(1).rename(["mask"])

        return mask.set(self._properties)

    # CGM - The image class must have a "time" method for the interpolation
    # I'm not sure if it needs to be built from the active pixels mask
    #   or could be built from the NDVI or QA band instead.
    @lazy_property
    def time(self):
        """Return an image of the 0 UTC time (in milliseconds)"""

        time = self.mask.double().multiply(0).add(utils.date_to_time_0utc(self._date)).rename(["time"])

        return time.set(self._properties)
